"""Encoder-only prompts for FTIC FDWA, using existing image Q/K/V projections."""
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from models.flic import ste_round, img2windows, windows2img

class Prompts(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(4,32,3,2,1),nn.GELU())
        self.levels=nn.ModuleList(nn.Sequential(nn.Conv2d(32,32,3,2,1),nn.GELU()) for _ in range(2))
        self.out=nn.ModuleList(nn.Sequential(nn.Conv2d(33,c,1),nn.GroupNorm(1,c)) for c in (96,144))
        self.gates=nn.ParameterList(nn.Parameter(torch.zeros(4)) for _ in range(4))

    def forward(self,x,roi):
        f=self.stem(torch.cat([x,roi],dim=1))
        result=[]
        for s,(layer,proj) in enumerate(zip(self.levels,self.out)):
            f=layer(f)
            m=F.max_pool2d(roi,4<<s)
            result.append(proj(torch.cat([f,m],dim=1)).permute(0,2,3,1).contiguous())
        return result

def window(a,qkv,kv,H,W,gate,shifted):
    h,w=a.H_sp,a.W_sp
    B=qkv.shape[1]
    if shifted:
        qkv=torch.roll(qkv,(-h//2,-w//2),(2,3))
        kv=torch.roll(kv,(-h//4,-w//4),(2,3))
    q,k,v=(a.im2win(t.reshape(B,H*W,-1),H,W) for t in qkv.unbind())
    def partition(t):
        tokens=img2windows(t.permute(0,3,1,2).contiguous(),h//2,w//2)
        return tokens.reshape(-1,h*w//4,a.num_heads,q.shape[-1]).transpose(1,2)
    pk,pv=map(partition,kv.unbind())
    q=q*a.scale
    bias=a.relative_position_bias_table[a.relative_position_index.flatten()].view(h*w,h*w,-1)
    logits=q@k.transpose(-2,-1)+bias.permute(2,0,1).contiguous().unsqueeze(0)
    base=a.attn_drop(logits.softmax(-1))@v
    joint=torch.cat((logits,q@pk.transpose(-2,-1)),dim=-1)
    guided=a.attn_drop(joint.softmax(-1))@torch.cat((v,pv),dim=-2)
    out=base+gate*(guided-base)
    out=windows2img(out.transpose(1,2).reshape(-1,h*w,a.dim),h,w,H,W)
    if shifted:
        out=torch.roll(out,(h//2,w//2),(1,2))
    return out.reshape(B,H*W,a.dim)

def block(layer,x,p,gates):
    t=layer.trans_block
    B,C,H,W=x.shape
    assert p.shape==(B,H//2,W//2,C) and t.qkv.bias is None
    z=layer.conv1_1(x).flatten(2).transpose(1,2)
    qkv=t.qkv(t.norm1(z)).reshape(B,H,W,3,C).permute(3,0,1,2,4)
    kv=F.linear(p,t.qkv.weight[C:]).reshape(B,H//2,W//2,2,C).permute(3,0,1,2,4)
    parts=[window(a,u,v,H,W,g,t.shift_size>0)
           for a,u,v,g in zip(t.attns,qkv.chunk(4,-1),kv.chunk(4,-1),torch.tanh(30*gates))]
    z=z+t.drop_path(t.proj(torch.cat(parts,dim=-1)))
    z=z+t.fm(t.ffn(t.norm2(z)),H,W)
    return x+layer.conv1_2(z.transpose(1,2).reshape(B,C,H,W))

def analyze(net,x,roi):
    prompts=net.prompts(x,roi)
    idx=0
    for i,layer in enumerate(net.g_a):
        if i in (1,2,4,5):
            x=block(layer,x,prompts[idx//2],net.prompts.gates[idx])
            idx+=1
        else:
            x=layer(x)
    return x,net.h_a(x)

def synthesize(net,yhat,zhat):
    return net.g_s(yhat)

def forward(net,x,roi):
    y,z=analyze(net,x,roi)
    _,pz=net.entropy_bottleneck(z)
    offset=net.entropy_bottleneck._get_medians()
    zhat=ste_round(z-offset)+offset
    scales=net.h_scale_s(zhat)
    means=net.h_mean_s(zhat)
    q=ste_round(y)
    mu,sigma,lrp=net.tca(torch.cat([means,scales],1),q)
    _,py=net.gaussian_conditional(y,sigma,mu)
    rec=synthesize(net,q+.5*torch.tanh(lrp),zhat)
    return dict(x_hat=rec,likelihoods=dict(y=py,z=pz),para=dict(y=y,means=mu,scales=sigma))

def augment(net,g):
    assert g in ('I','J','K') and list(net.config)==[2]*6
    net.prompts=Prompts()
    net.forward=MethodType(forward,net)
