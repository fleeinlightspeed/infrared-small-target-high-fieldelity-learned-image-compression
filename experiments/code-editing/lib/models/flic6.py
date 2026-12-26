from compressai.entropy_models import EntropyBottleneck
from compressai.models import CompressionModel
from compressai.layers import (
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
    subpel_conv3x3,
)
import torch.nn as nn
from torch import Tensor
import torch

from einops import rearrange
from einops.layers.torch import Rearrange
from .entropy_models import GsnConditionalLocScaleShift
from .tca import TCA_EntropyModel
from timm.models.layers import  DropPath


def img2windows(img, H_sp, W_sp):
    """
    Input: Image (B, C, H, W)
    Output: Window Partition (B', N, C)
    """
    B, C, H, W = img.shape
    img_reshape = img.view(B, C, H // H_sp, H_sp, W // W_sp, W_sp)
    img_perm = img_reshape.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, H_sp* W_sp, C)
    return img_perm


def windows2img(img_splits_hw, H_sp, W_sp, H, W):
    """
    Input: Window Partition (B', N, C)
    Output: Image (B, H, W, C)
    """
    B = int(img_splits_hw.shape[0] / (H * W / H_sp / W_sp))

    img = img_splits_hw.view(B, H // H_sp, W // W_sp, H_sp, W_sp, -1)
    img = img.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return img


def ste_round(x: Tensor) -> Tensor:
    return torch.round(x) - x.detach() + x

class WindowAttention(nn.Module):
    def __init__(self, dim, idx, split_size=8, dim_out=None, num_heads=6, attn_drop=0., proj_drop=0., qk_scale=None, position_bias=True):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out or dim
        self.split_size = split_size
        self.num_heads = num_heads
        self.idx = idx
        self.position_bias = position_bias

        head_dim = dim // num_heads

        self.scale = qk_scale or head_dim ** -0.5

        if idx == 0:
            H_sp, W_sp = self.split_size*2, self.split_size*2
        elif idx == 1:
            H_sp, W_sp = self.split_size//2, self.split_size//2
        elif idx == 2:
            H_sp, W_sp = self.split_size//2, self.split_size*2
        elif idx == 3:
            H_sp, W_sp = self.split_size*2, self.split_size//2
        else:
            print ("ERROR MODE", idx)
            exit(0)
        self.H_sp = H_sp
        self.W_sp = W_sp
        window_size = [H_sp,W_sp]
        self.attn_drop = nn.Dropout(attn_drop)
        self.window_size = window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)


    def im2win(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(-2,-1).contiguous().view(B, C, H, W)
        x = img2windows(x, self.H_sp, self.W_sp)
        x = x.reshape(-1, self.H_sp* self.W_sp, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, qkv, H, W, mask=None):
        """
        Input: qkv: (B, 3*L, C), H, W, mask: (B, N, N), N is the window size
        Output: x (B, H, W, C)
        """
        q,k,v = qkv[0], qkv[1], qkv[2]

        B, L, C = q.shape
        assert L == H * W, "flatten img_tokens has wrong size"

        # partition the q,k,v, image to window
        q = self.im2win(q, H, W)
        k = self.im2win(k, H, W)
        v = self.im2win(v, H, W)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)
        N = attn.shape[3]

        # use mask for shift window
        if mask is not None:
            nW = mask.shape[0]

            attn = attn.view(B, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = nn.functional.softmax(attn, dim=-1, dtype=attn.dtype)
        attn = self.attn_drop(attn)

        x = (attn @ v)
        x = x.transpose(1, 2).reshape(-1, self.H_sp* self.W_sp, C)  # B head N N @ B head N C

        # merge the window, window to image
        x = windows2img(x, self.H_sp, self.W_sp, H, W)  # B H' W' C

        return x



class Swin_FDWA(nn.Module):

    def __init__(self, dim,  num_heads,
                 window_size=8,  window_size_fm=16, shift_size=4, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.split_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm1 = norm_layer(dim)
        self.branch_num = 4
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

        self.attns = nn.ModuleList([
                WindowAttention(
                    dim//self.branch_num ,  idx = i,
                    split_size=window_size, num_heads=num_heads//self.branch_num , dim_out=dim//self.branch_num ,
                    qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop, position_bias=True)
                for i in range(self.branch_num)])


        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.fm = WindowFrequencyModulation(dim,window_size_fm)

        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )
        self.norm2 = norm_layer(dim)


    def calculate_mask(self, H, W,split_size=[8,8]):
        # The implementation builds on Swin Transformer code https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_transformer.py
        # calculate attention mask for Rwin
        img_mask_0 = torch.zeros((1, H, W, 1)).cpu() # 1 H W 1 idx=0
        shift_size =(split_size[0]//2,split_size[1]//2)

        h_slices_0 = (slice(0, -split_size[0]),
                    slice(-split_size[0], -shift_size[0]),
                    slice(-shift_size[0], None))
        w_slices_0 = (slice(0, -split_size[1]),
                    slice(-split_size[1], -shift_size[1]),
                    slice(-shift_size[1], None))

        cnt = 0
        for h in h_slices_0:
            for w in w_slices_0:
                img_mask_0[:, h, w, :] = cnt
                cnt +=1


        # calculate mask for H-Shift
        img_mask_0 = img_mask_0.view(1, H // split_size[0], split_size[0], W // split_size[1], split_size[1], 1)
        img_mask_0 = img_mask_0.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, split_size[0], split_size[1], 1) # nW, sw[0], sw[1], 1
        mask_windows_0 = img_mask_0.view(-1, split_size[0] * split_size[1])
        attn_mask_0 = mask_windows_0.unsqueeze(1) - mask_windows_0.unsqueeze(2)
        attn_mask_0 = attn_mask_0.masked_fill(attn_mask_0 != 0, float(-100.0)).masked_fill(attn_mask_0 == 0, float(0.0))

        # calculate mask for V-Shift

        return attn_mask_0

    def forward(self, x, x_size):
        H , W = x_size
        B, L, C = x.shape
        assert L == H * W, "flatten img_tokens has wrong size"
        img = self.norm1(x)
        qkv = self.qkv(img).reshape(B, -1, 3, C).permute(2, 0, 1, 3) # 3, B, HW, C

        if self.shift_size>0:
            qkv = qkv.view(3, B, H, W, C)

            qkv0,qkv1,qkv2,qkv3= qkv.chunk(4,4)
            qkv_0 = torch.roll(qkv0, shifts=(-self.split_size,-self.split_size), dims=(2, 3))
            qkv_0 = qkv_0.view(3, B, L, C//4)

            qkv_1 = torch.roll(qkv1, shifts=(-self.split_size//4,-self.split_size//4), dims=(2, 3))
            qkv_1 = qkv_1.view(3, B, L, C//4)

            qkv_2 = torch.roll(qkv2, shifts=(-self.split_size//4,-self.split_size), dims=(2, 3))
            qkv_2 = qkv_2.view(3, B, L, C//4)

            qkv_3 = torch.roll(qkv3, shifts=(-self.split_size,-self.split_size//4), dims=(2, 3))
            qkv_3 = qkv_3.view(3, B, L, C//4)

            x1_shift = self.attns[0](qkv_0, H, W)
            x2_shift = self.attns[1](qkv_1, H, W)
            x3_shift = self.attns[2](qkv_2, H, W)
            x4_shift = self.attns[3](qkv_3, H, W)

            x1 = torch.roll(x1_shift, shifts=(self.split_size, self.split_size), dims=(1, 2))
            x2 = torch.roll(x2_shift, shifts=(self.split_size//4, self.split_size//4), dims=(1, 2))
            x3 = torch.roll(x3_shift, shifts=(self.split_size//4, self.split_size), dims=(1, 2))
            x4 = torch.roll(x4_shift, shifts=(self.split_size, self.split_size//4), dims=(1, 2))

            x1 = x1.view(B, L, C//4)
            x2 = x2.view(B, L, C//4)
            x3 = x3.view(B, L, C//4)
            x4 = x4.view(B, L, C//4)
            # Concat
            attened_x = torch.cat([x1,x2,x3,x4], dim=2)


        else:
            qkv0,qkv1,qkv2,qkv3= qkv.chunk(4,3)
            x1 = self.attns[0](qkv0, H, W).view(B, L, C//4)
            x2 = self.attns[1](qkv1, H, W).view(B, L, C//4)
            x3 = self.attns[2](qkv2, H, W).view(B, L, C//4)
            x4 = self.attns[3](qkv3, H, W).view(B, L, C//4)
            # Concat
            attened_x = torch.cat([x1,x2,x3,x4], dim=2)

        attened_x = self.proj(attened_x)
        x = x + self.drop_path(attened_x)
        x = x + self.fm(self.ffn(self.norm2(x)),H,W)

        return x



class WindowFrequencyModulation(nn.Module):
    def __init__(self, dim, window_size):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.ratio = 1
        self.complex_weight= nn.Parameter(torch.cat((torch.ones(self.window_size, self.window_size//2+1, self.ratio*dim, 1, dtype=torch.float32),\
        torch.zeros(self.window_size, self.window_size//2+1, self.ratio*dim, 1, dtype=torch.float32)),dim=-1))
    def forward(self, x, H,W,spatial_size=None):
        B,L,C = x.shape

        x = x.view(B,H,W,self.ratio*C)
        B, H,W, C = x.shape

        x = rearrange(x, 'b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c', p1=self.window_size, p2=self.window_size)

        x = x.to(torch.float32)

        x= torch.fft.rfft2(x,dim=(3, 4), norm='ortho')

        weight = torch.view_as_complex(self.complex_weight)
        x = x * weight
        x = torch.fft.irfft2(x, s=(self.window_size, self.window_size), dim=(3, 4), norm='ortho')

        x = rearrange(x, 'b w1 w2 p1 p2 c -> b (w1 p1) (w2 p2) c ')

        x = x.view(B, -1, C)
        return x


class BasicBandBlock(nn.Module):
    """Lightweight ResNet basic block for one WPT root-band group."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + identity
        return self.relu(out)


class BandResAdapter(nn.Module):
    """Per-root-band WPT adapter: 1x1 align, local ResBlock, 1x1 organize."""
    def __init__(self, in_channels, branch_channels):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
            BasicBandBlock(branch_channels),
            nn.Conv2d(branch_channels, branch_channels, 1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.adapter(x)


class WaveletPacketBandResPyramid(nn.Module):
    """Haar WPT pyramid with independent LL/LH/HL/HH BandResAdapter branches."""
    def __init__(self, in_channels, stage_channels):
        super().__init__()
        if len(stage_channels) != 3:
            raise ValueError("stage_channels must contain the /2, /4, and /8 dimensions")

        self.num_levels = len(stage_channels)
        self.level_adapters = nn.ModuleList()
        for level_idx, out_channels in enumerate(stage_channels):
            group_channels = in_channels * (4 ** level_idx)
            branch_channels = out_channels // 4
            self.level_adapters.append(nn.ModuleList([
                BandResAdapter(group_channels, branch_channels) for _ in range(4)
            ]))

    def _haar(self, x):
        B,C,H,W = x.shape
        if H % 2 != 0 or W % 2 != 0:
            raise ValueError("Wavelet packet input height and width must be even")
        x = x.view(B,C,H//2,2,W//2,2).permute(0,1,3,5,2,4).contiguous()
        x00 = x[:,:,0,0,:,:]; x01 = x[:,:,0,1,:,:]
        x10 = x[:,:,1,0,:,:]; x11 = x[:,:,1,1,:,:]
        LL = (x00+x01+x10+x11)*0.5
        LH = (x00-x01+x10-x11)*0.5
        HL = (x00+x01-x10-x11)*0.5
        HH = (x00-x01-x10+x11)*0.5
        return LL, LH, HL, HH

    _split_bands = _haar

    def _next_level(self, root_groups):
        next_groups = []
        for root_group in root_groups:
            child_bands = []
            for band in root_group:
                child_bands.extend(self._split_bands(band))
            next_groups.append(child_bands)
        return next_groups

    def _merge_level(self, root_groups, level_idx):
        adapted_groups = []
        for root_idx, root_group in enumerate(root_groups):
            root_features = torch.cat(root_group, dim=1)
            adapted_groups.append(self.level_adapters[level_idx][root_idx](root_features))
        return adapted_groups

    def forward(self, x):
        root_groups = [[band] for band in self._split_bands(x)]
        features = []
        for level_idx in range(self.num_levels):
            features.append(self._merge_level(root_groups, level_idx))
            if level_idx < self.num_levels - 1:
                root_groups = self._next_level(root_groups)
        return features


class WindowRootBandCrossAttentionFusion(nn.Module):
    """Root-band window QKV cross-attention with level-specific window schedules."""
    BAND_NAMES = ("LL", "LH", "HL", "HH")
    WINDOW_SCHEDULES = {
        1: {"LL": (8,), "LH": (8, 4), "HL": (8, 4), "HH": (8, 4)},
        2: {"LL": (16,), "LH": (8,), "HL": (8,), "HH": (8,)},
        3: {"LL": (16,), "LH": (16,), "HL": (16,), "HH": (8,)},
    }

    def __init__(self, channels, stage_index):
        super().__init__()
        if channels % 4 != 0:
            raise ValueError("channels must be divisible by four root-band groups")
        if stage_index not in self.WINDOW_SCHEDULES:
            raise ValueError("stage_index must be 1, 2, or 3")

        branch_channels = channels // 4
        self.stage_index = stage_index
        self.schedule = self.WINDOW_SCHEDULES[stage_index]
        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.ModuleList([nn.LayerNorm(branch_channels) for _ in range(4)])
        self.branch_specs = []
        self.q_projs = nn.ModuleList()
        self.k_projs = nn.ModuleList()
        self.v_projs = nn.ModuleList()
        self.relative_position_bias_tables = nn.ParameterList()

        for band_idx, band_name in enumerate(self.BAND_NAMES):
            windows = self.schedule[band_name]
            out_channels = branch_channels // len(windows)
            if out_channels * len(windows) != branch_channels:
                raise ValueError("branch_channels must be divisible by the number of band windows")

            for window_size in windows:
                spec_idx = len(self.branch_specs)
                self.branch_specs.append((band_idx, band_name, window_size, out_channels))
                self.q_projs.append(nn.Linear(channels, out_channels))
                self.k_projs.append(nn.Linear(branch_channels, out_channels))
                self.v_projs.append(nn.Linear(branch_channels, out_channels))
                self.relative_position_bias_tables.append(
                    nn.Parameter(torch.zeros((2 * window_size - 1) * (2 * window_size - 1)))
                )
                self.register_buffer(
                    f"relative_position_index_{spec_idx}",
                    self._build_relative_position_index(window_size),
                )

        self.out_proj = nn.Linear(channels, channels)
        self.dw_pos = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=True,
        )
        self.alpha = nn.Parameter(torch.tensor(1e-2, dtype=torch.float32))

    def _build_relative_position_index(self, window_size):
        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size),
            torch.arange(window_size),
            indexing="ij",
        ))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        return relative_coords.sum(-1)

    def _resize_rel_bias(self, table, base_window_size, window_size, spec_idx):
        if window_size == base_window_size:
            index = getattr(self, f"relative_position_index_{spec_idx}")
            return table[index.reshape(-1)].reshape(window_size * window_size, window_size * window_size)

        coords = torch.stack(torch.meshgrid(
            torch.arange(window_size, device=table.device),
            torch.arange(window_size, device=table.device),
            indexing="ij",
        ))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += base_window_size - 1
        relative_coords[:, :, 1] += base_window_size - 1
        relative_coords[:, :, 0].clamp_(0, 2 * base_window_size - 2)
        relative_coords[:, :, 1].clamp_(0, 2 * base_window_size - 2)
        relative_coords[:, :, 0] *= 2 * base_window_size - 1
        relative_index = relative_coords.sum(-1)
        return table[relative_index.reshape(-1)].reshape(window_size * window_size, window_size * window_size)

    def _window_attention(self, q_map, k_map, v_map, window_size, bias_table, spec_idx):
        B, C, H, W = q_map.shape
        window_size = min(window_size, H, W)
        pad_h = (window_size - H % window_size) % window_size
        pad_w = (window_size - W % window_size) % window_size

        if pad_h or pad_w:
            q_map = torch.nn.functional.pad(q_map, (0, pad_w, 0, pad_h))
            k_map = torch.nn.functional.pad(k_map, (0, pad_w, 0, pad_h))
            v_map = torch.nn.functional.pad(v_map, (0, pad_w, 0, pad_h))

        Hp, Wp = q_map.shape[-2:]
        q = img2windows(q_map, window_size, window_size)
        k = img2windows(k_map, window_size, window_size)
        v = img2windows(v_map, window_size, window_size)

        rel_bias = self._resize_rel_bias(bias_table, self.branch_specs[spec_idx][2], window_size, spec_idx)
        logits = (q @ k.transpose(-2, -1)) * (C ** -0.5) + rel_bias.unsqueeze(0)
        attn = torch.softmax(logits, dim=-1)
        out = attn @ v
        out = windows2img(out, window_size, window_size, Hp, Wp).permute(0, 3, 1, 2).contiguous()

        if pad_h or pad_w:
            out = out[:, :, :H, :W]
        return out

    def forward(self, y_cnn, wpt_groups):
        if len(wpt_groups) != 4:
            raise ValueError("wpt_groups must contain LL, LH, HL, and HH root-band tensors")
        B, C, H, W = y_cnn.shape
        q_tokens = self.norm_q(y_cnn.flatten(2).transpose(1, 2))
        q_maps = []
        k_maps = []
        v_maps = []

        for spec_idx, (band_idx, _, _, out_channels) in enumerate(self.branch_specs):
            band_feature = wpt_groups[band_idx]
            band_tokens = band_feature.flatten(2).transpose(1, 2)
            band_tokens = self.norm_kv[band_idx](band_tokens)
            q_maps.append(
                self.q_projs[spec_idx](q_tokens).transpose(1, 2).reshape(B, out_channels, H, W)
            )
            k_maps.append(
                self.k_projs[spec_idx](band_tokens).transpose(1, 2).reshape(B, out_channels, H, W)
            )
            v_maps.append(
                self.v_projs[spec_idx](band_tokens).transpose(1, 2).reshape(B, out_channels, H, W)
            )

        outputs = []
        for spec_idx, (_, _, window_size, _) in enumerate(self.branch_specs):
            outputs.append(self._window_attention(
                q_maps[spec_idx],
                k_maps[spec_idx],
                v_maps[spec_idx],
                window_size,
                self.relative_position_bias_tables[spec_idx],
                spec_idx,
            ))

        attn_out = torch.cat(outputs, dim=1)
        attn_out = self.out_proj(attn_out.flatten(2).transpose(1, 2))
        attn_out = attn_out.transpose(1, 2).reshape(B, C, H, W)
        attn_out = attn_out + self.dw_pos(attn_out)
        with torch.no_grad():
            cnn_norm = y_cnn.detach().norm()
            attn_norm = attn_out.detach().norm()
            scaled_attn_norm = (self.alpha.detach() * attn_out.detach()).norm()
            self.last_alpha = self.alpha.detach()
            self.last_cnn_norm = cnn_norm
            self.last_attn_norm = attn_norm
            self.last_scaled_attn_norm = scaled_attn_norm
            self.last_contrib_ratio = scaled_attn_norm / (cnn_norm + 1e-8)
        return y_cnn + self.alpha * attn_out


class FAT_Block(nn.Module):
    def __init__(self, trans_dim, head_dim, window_size, window_size_fm,drop_path, type='W',hyper=False):
        """ SwinTransformer and Conv Block
        """
        super(FAT_Block, self).__init__()
        self.trans_dim = trans_dim
        self.head_dim = head_dim

        self.drop_path = drop_path
        self.type = type
        assert self.type in ['W', 'SW']

        self.trans_block =  Swin_FDWA(
                dim=trans_dim,
                num_heads=head_dim,
                window_size=window_size,
                window_size_fm=window_size_fm,
                shift_size=0 if (type=='W') else window_size//2)


        self.conv1_1 = nn.Conv2d(self.trans_dim, self.trans_dim, 1, 1, 0, bias=True)
        self.conv1_2 = nn.Conv2d(self.trans_dim, self.trans_dim, 1, 1, 0, bias=True)

    def forward(self, x):
        trans_x = self.conv1_1(x)
        b,c,h,w = trans_x.shape
        trans_x = Rearrange('b c h w -> b (h w)c')(trans_x)
        trans_x = self.trans_block(trans_x,(h,w))
        trans_x = Rearrange('b (h w) c -> b c h w',h=h,w=w)(trans_x)

        res = self.conv1_2(trans_x)

        x = x + res
        return x


class FrequencyAwareTransFormer6(CompressionModel):
    """FTIC with band-wise WPT adapters and level-specific window cross-attention."""
    wavelet_packet_class = WaveletPacketBandResPyramid

    def __init__(self, config=[2,2,2,2,2,2], head_dim=[8,16,32,32,16,8], drop_path_rate=0, N=128, M=320, num_slices=5, max_support_slices=5, use_fourth_wavelet=False, **kwargs):
        super().__init__()
        self.config = config; self.head_dim = head_dim; self.window_size = 8
        self.num_slices = num_slices; self.max_support_slices = max_support_slices
        self.tca_depth = 12; self.tca_ratio = 4; self.lower_bound = 0.01
        self.use_fourth_wavelet = use_fourth_wavelet
        self.M = M
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(config))]
        N1,N2,N3 = 96,144,256

        self.wavelet_packet = self.wavelet_packet_class(3, (N1, N2, N3))
        self.s1_cnn = ResidualBlockWithStride(3, N1, stride=2)
        self.s2_fat = nn.Sequential(*[FAT_Block(N1,head_dim[0],8,16,dpr[i],'W' if not i%2 else 'SW') for i in range(config[0])])
        self.s2_down = ResidualBlockWithStride(N1, N2, stride=2)
        self.s3_fat = nn.Sequential(*[FAT_Block(N2,head_dim[1],8,16,dpr[i+2],'W' if not i%2 else 'SW') for i in range(config[1])])
        self.s3_down = ResidualBlockWithStride(N2, N3, stride=2)
        self.s4_fat = nn.Sequential(*[FAT_Block(N3,head_dim[2],8,16,dpr[i+4],'W' if not i%2 else 'SW') for i in range(config[2])])
        self.s4_down = conv3x3(N3, M, stride=2)

        if config[3:]:
            dr = dpr[::-1]
            self.s5_up = ResidualBlockUpsample(M, N3, 2)
            self.s5_fat = nn.Sequential(*[FAT_Block(N3,head_dim[3],8,16,dr[i],'W' if not i%2 else 'SW') for i in range(config[3])])
            self.s6_up = ResidualBlockUpsample(N3, N2, 2)
            self.s6_fat = nn.Sequential(*[FAT_Block(N2,head_dim[4],8,16,dr[i+2],'W' if not i%2 else 'SW') for i in range(config[4])])
            self.s7_up = ResidualBlockUpsample(N2, N1, 2)
            self.s7_fat = nn.Sequential(*[FAT_Block(N1,head_dim[5],8,16,dr[i+4],'W' if not i%2 else 'SW') for i in range(config[5])])
            self.s8_up = subpel_conv3x3(N1, 3, 2)

        self.ha_down = nn.Sequential(*[FAT_Block(N*2,32,2,4,0,'W' if not i%2 else 'SW',True) for i in range(config[0])], conv3x3(2*N,192,stride=2))
        self.h_a = nn.Sequential(ResidualBlockWithStride(320,N3,2),*self.ha_down)
        self.hs1 = nn.Sequential(*[FAT_Block(N*2,32,2,4,0,'W' if not i%2 else 'SW',True) for i in range(config[3])], subpel_conv3x3(2*N,320,2))
        self.h_mean_s = nn.Sequential(ResidualBlockUpsample(192,2*N,2),*self.hs1)
        self.hs2 = nn.Sequential(*[FAT_Block(N*2,32,2,4,0,'W' if not i%2 else 'SW',True) for i in range(config[3])], subpel_conv3x3(2*N,320,2))
        self.h_scale_s = nn.Sequential(ResidualBlockUpsample(192,2*N,2),*self.hs2)
        self.tca = TCA_EntropyModel(dim=M,ratio=self.tca_ratio,depth=self.tca_depth,slices=self.num_slices)
        self.entropy_bottleneck = EntropyBottleneck(192)
        self.gaussian_conditional = GsnConditionalLocScaleShift(num_scales=256,num_means=100,min_scale=self.lower_bound,tail_mass=(2**(-8)))
        self.cross_1 = WindowRootBandCrossAttentionFusion(N1, stage_index=1)
        self.cross_2 = WindowRootBandCrossAttentionFusion(N2, stage_index=2)
        self.cross_3 = WindowRootBandCrossAttentionFusion(N3, stage_index=3)

    def _cross_attention_logs(self):
        logs = {}
        for idx, module in enumerate((self.cross_1, self.cross_2, self.cross_3), start=1):
            logs[f"cross_{idx}_alpha"] = module.alpha.detach().reshape(1)
            contrib = getattr(module, "last_contrib_ratio", module.alpha.detach().new_tensor(0.0))
            logs[f"cross_{idx}_contrib"] = contrib.detach().reshape(1)
        return logs

    def forward(self, x):
        wpt_features = self.wavelet_packet(x)
        wpt1_groups, wpt2_groups, wpt3_groups = wpt_features[:3]
        # Stage 1: /2 WPT root-band groups + high-frequency multi-scale window attention.
        y_cnn = self.s1_cnn(x)
        y = self.cross_1(y_cnn, wpt1_groups)
        # Stage 2
        y_f = self.s2_fat(y)
        y_cnn = self.s2_down(y_f)
        y = self.cross_2(y_cnn, wpt2_groups)
        # Stage 3
        y_f = self.s3_fat(y)
        y_cnn = self.s3_down(y_f)
        y = self.cross_3(y_cnn, wpt3_groups)
        # Stage 4
        y_f = self.s4_fat(y)
        y = self.s4_down(y_f)
        y_shape = y.shape[2:]; z = self.h_a(y)
        _, z_likelihoods = self.entropy_bottleneck(z)
        z_hat = ste_round(z - self.entropy_bottleneck._get_medians()) + self.entropy_bottleneck._get_medians()
        sh = self.h_scale_s(z_hat); mh = self.h_mean_s(z_hat)
        y_hat = ste_round(y)
        means, scales, lrp = self.tca(torch.cat((mh,sh),dim=1), y_hat)
        _, y_likelihoods = self.gaussian_conditional(y, scales, means)
        lrp = 0.5 * torch.tanh(lrp); y_hat += lrp
        if hasattr(self,'s6_fat'):
            x_hat = self.s5_up(y_hat); x_hat = self.s5_fat(x_hat)
            x_hat = self.s6_up(x_hat); x_hat = self.s6_fat(x_hat)
            x_hat = self.s7_up(x_hat); x_hat = self.s7_fat(x_hat)
            x_hat = self.s8_up(x_hat)
        else: x_hat = y
        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "para": {"means": means, "scales": scales, "y": y},
            "cross_attention": self._cross_attention_logs(),
        }
