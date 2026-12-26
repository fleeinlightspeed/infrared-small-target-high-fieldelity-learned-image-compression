import math
import os
import random
from typing import Iterable, Optional, Sequence, Tuple


Pixel = Tuple[int, int]


def choose_target_crop_top_left(
    width: int,
    height: int,
    patch_size: int,
    target_pixels: Sequence[Pixel],
    rng: Optional[random.Random] = None,
) -> Pixel:
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")

    rng = rng or random
    max_top = max(height - patch_size, 0)
    max_left = max(width - patch_size, 0)

    if not target_pixels:
        return (
            rng.randint(0, max_top) if max_top > 0 else 0,
            rng.randint(0, max_left) if max_left > 0 else 0,
        )

    target_y, target_x = rng.choice(list(target_pixels))
    top_min = max(target_y - patch_size + 1, 0)
    top_max = min(target_y, max_top)
    left_min = max(target_x - patch_size + 1, 0)
    left_max = min(target_x, max_left)

    top = top_min if top_min >= top_max else rng.randint(top_min, top_max)
    left = left_min if left_min >= left_max else rng.randint(left_min, left_max)
    return top, left


def choose_stage2_crop_top_left(
    width: int,
    height: int,
    patch_size: int,
    target_pixels: Sequence[Pixel],
    target_crop_prob: float = 0.9,
    rng: Optional[random.Random] = None,
) -> Pixel:
    if not 0.0 <= target_crop_prob <= 1.0:
        raise ValueError("target_crop_prob must be in [0, 1]")

    rng = rng or random
    if target_pixels and rng.random() < target_crop_prob:
        return choose_target_crop_top_left(
            width=width,
            height=height,
            patch_size=patch_size,
            target_pixels=target_pixels,
            rng=rng,
        )

    return choose_target_crop_top_left(
        width=width,
        height=height,
        patch_size=patch_size,
        target_pixels=[],
        rng=rng,
    )


def collect_target_pixels(mask_image) -> Iterable[Pixel]:
    width, height = mask_image.size
    pixels = mask_image.load()
    coords = []
    for y in range(height):
        for x in range(width):
            if pixels[x, y] > 0:
                coords.append((y, x))
    return coords


def build_flic_to_flic6_mapping(target=None):
    from models.flic import FrequencyAwareTransFormer
    from models.flic6 import FrequencyAwareTransFormer6

    flic = FrequencyAwareTransFormer()
    if target is None:
        target = FrequencyAwareTransFormer6()
    flic_dict = flic.state_dict()
    target_dict = target.state_dict()

    enc_prefix_map = {
        "g_a.0.": "s1_cnn.",
        "g_a.1.": "s2_fat.0.",
        "g_a.2.": "s2_fat.1.",
        "g_a.3.": "s2_down.",
        "g_a.4.": "s3_fat.0.",
        "g_a.5.": "s3_fat.1.",
        "g_a.6.": "s3_down.",
        "g_a.7.": "s4_fat.0.",
        "g_a.8.": "s4_fat.1.",
        "g_a.9.": "s4_down.",
    }
    dec_prefix_map = {
        "g_s.0.": "s5_up.",
        "g_s.1.": "s5_fat.0.",
        "g_s.2.": "s5_fat.1.",
        "g_s.3.": "s6_up.",
        "g_s.4.": "s6_fat.0.",
        "g_s.5.": "s6_fat.1.",
        "g_s.6.": "s7_up.",
        "g_s.7.": "s7_fat.0.",
        "g_s.8.": "s7_fat.1.",
        "g_s.9.": "s8_up.",
    }
    hyper_prefix_map = {
        "ha_down.0.": "h_a.1.",
        "ha_down.1.": "h_a.2.",
        "ha_down.2.": "h_a.3.",
        "hs1.0.": "h_mean_s.1.",
        "hs1.1.": "h_mean_s.2.",
        "hs1.2.": "h_mean_s.3.",
        "hs2.0.": "h_scale_s.1.",
        "hs2.1.": "h_scale_s.2.",
        "hs2.2.": "h_scale_s.3.",
    }
    all_prefixes = {**enc_prefix_map, **dec_prefix_map, **hyper_prefix_map}

    mapping = {}
    for k2 in sorted(target_dict):
        if k2 in flic_dict and target_dict[k2].shape == flic_dict[k2].shape:
            mapping[k2] = k2
        else:
            for flic_prefix, target_prefix in all_prefixes.items():
                if k2.startswith(target_prefix):
                    k1 = flic_prefix + k2[len(target_prefix):]
                    if k1 in flic_dict and flic_dict[k1].shape == target_dict[k2].shape:
                        mapping[k2] = k1
                    break

    matched_count = sum(1 for k2 in mapping if mapping[k2] in flic_dict)
    new_count = len(target_dict) - matched_count
    print(f"  FLIC->FLIC6 mapping: {matched_count} migrated, {new_count} new (window BWRCA/WPT/etc.)")

    del flic, target
    return mapping


class TargetWeightedRDLoss:
    def __init__(
        self,
        lmbda_bg=0.0018,
        beta=1.0,
        target_min_pixels=16,
        target_ratio_max=1024,
        eps=1e-8,
    ):
        self.lmbda_bg = lmbda_bg
        self.beta = beta
        self.target_min_pixels = target_min_pixels
        self.target_ratio_max = target_ratio_max
        self.eps = eps

    def __call__(self, output, target, mask):
        return self.forward(output, target, mask)

    def forward(self, output, target, mask):
        import torch

        N, _, H, W = target.size()
        out = {}
        num_pixels = N * H * W

        out["bpp_loss"] = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )

        is_target = mask > 0.5
        is_bg = ~is_target
        mse_pixel = (output["x_hat"] - target) ** 2

        n_tgt = is_target.flatten(1).sum(dim=1)
        n_bg = H * W - n_tgt
        has_tgt = n_tgt > 0
        ratio = (n_bg / n_tgt.clamp(min=1)).detach()
        ratio_denom = n_tgt.clamp(min=self.target_min_pixels)
        r_eff = (n_bg / ratio_denom).clamp(max=self.target_ratio_max)
        r_eff = torch.where(has_tgt, r_eff, torch.ones_like(r_eff)).detach()

        target_mask = is_target.expand_as(mse_pixel)
        bg_mask = is_bg.expand_as(mse_pixel)
        target_mask_f = target_mask.float()
        bg_mask_f = bg_mask.float()
        dims = (1, 2, 3)

        d_bg = (mse_pixel * bg_mask_f).mean(dim=dims)
        d_tgt = (mse_pixel * target_mask_f).mean(dim=dims)
        d_full = d_bg + d_tgt
        d_w = d_bg + r_eff * d_tgt
        scale = (d_full / (d_w + self.eps)).detach()
        d_norm = d_w * scale
        d_w_over_full = (d_w / (d_full + self.eps)).detach()
        w_bg_eff = self.lmbda_bg * scale
        w_tgt_eff = self.lmbda_bg * scale * r_eff

        if has_tgt.any():
            ratio_nonempty = ratio[has_tgt].mean().detach()
            r_eff_nonempty = r_eff[has_tgt].mean().detach()
            r_eff_median_nonempty = r_eff[has_tgt].median().detach()
        else:
            ratio_nonempty = torch.tensor(0.0, device=mse_pixel.device)
            r_eff_nonempty = torch.tensor(0.0, device=mse_pixel.device)
            r_eff_median_nonempty = torch.tensor(0.0, device=mse_pixel.device)

        mse_bg = (
            mse_pixel[bg_mask].mean()
            if bg_mask.any()
            else torch.tensor(0.0, device=mse_pixel.device)
        )
        mse_target = (
            mse_pixel[target_mask].mean()
            if is_target.any()
            else torch.tensor(0.0, device=mse_pixel.device)
        )
        w_tgt = self.lmbda_bg * r_eff

        out["d_bg"] = d_bg.mean()
        out["d_tgt"] = d_tgt.mean()
        out["d_full"] = d_full.mean()
        out["d_w"] = d_w.mean()
        out["d_norm"] = d_norm.mean()
        out["distortion_scale"] = scale.mean()
        out["d_w_over_full"] = d_w_over_full.mean()
        out["w_bg_eff"] = w_bg_eff.mean().detach()
        out["w_tgt_eff"] = w_tgt_eff.mean().detach()
        out["mse_bg"] = mse_bg
        out["mse_tgt"] = mse_target
        out["ratio"] = ratio.mean()
        out["ratio_nonempty"] = ratio_nonempty
        out["r_eff"] = r_eff.mean()
        out["r_eff_nonempty"] = r_eff_nonempty
        out["r_eff_median_nonempty"] = r_eff_median_nonempty
        out["w_tgt"] = w_tgt.mean()
        out["w_tgt_median"] = w_tgt.median().detach()
        out["n_tgt_mean"] = n_tgt.float().mean().detach()
        out["empty_ratio"] = (~has_tgt).float().mean().detach()
        out["loss"] = (
            self.beta * out["bpp_loss"]
            + self.lmbda_bg * 255 * 255 * d_norm.mean()
        )
        out["score_loss"] = (
            0.75 * out["bpp_loss"]
            + self.lmbda_bg * 255 * 255 * d_norm.mean()
        ).detach()
        return out


def configure_optimizers(net, args):
    import torch.optim as optim

    parameters = {
        n for n, p in net.named_parameters()
        if not n.endswith(".quantiles") and p.requires_grad
    }
    aux_parameters = {
        n for n, p in net.named_parameters()
        if n.endswith(".quantiles") and p.requires_grad
    }
    alpha_parameters = {
        n for n in parameters
        if n.endswith(".alpha")
    }
    main_parameters = parameters - alpha_parameters
    params_dict = dict(net.named_parameters())
    assert len(parameters & aux_parameters) == 0

    optimizer = optim.Adam(
        [
            {
                "params": [params_dict[n] for n in sorted(main_parameters)],
                "lr": args.learning_rate,
            },
            {
                "params": [params_dict[n] for n in sorted(alpha_parameters)],
                "lr": args.learning_rate,
                "weight_decay": 0.0,
            },
        ],
        lr=args.learning_rate,
    )
    aux_optimizer = optim.Adam(
        (params_dict[n] for n in sorted(aux_parameters)),
        lr=args.aux_learning_rate,
    )
    return optimizer, aux_optimizer


def _base(model):
    import torch.nn as nn

    return model.module if isinstance(model, nn.DataParallel) else model


def _log_scalar(value):
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().float().mean().item()
    except Exception:
        pass
    return float(value)


def _cross_attention_log_values(output):
    logs = output.get("cross_attention", {})
    alphas = []
    contribs = []
    for idx in range(1, 4):
        alphas.append(_log_scalar(logs.get(f"cross_{idx}_alpha", 0.0)))
        contribs.append(_log_scalar(logs.get(f"cross_{idx}_contrib", 0.0)))
    return alphas, contribs


def train_one_epoch(model, criterion, train_dataloader, optimizer,
                    aux_optimizer, epoch, clip_max_norm):
    import torch
    from tqdm import tqdm

    model.train()
    device = next(model.parameters()).device

    pbar = tqdm(train_dataloader, desc=f"Train Epoch {epoch}", leave=True)
    for img, mask in pbar:
        img, mask = img.to(device), mask.to(device)

        optimizer.zero_grad()
        if aux_optimizer is not None:
            aux_optimizer.zero_grad()

        out_net = model(img)
        out_criterion = criterion(out_net, img, mask)
        alphas, contribs = _cross_attention_log_values(out_net)

        out_criterion["loss"].backward()
        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()

        optimizer.zero_grad()
        if aux_optimizer is not None:
            aux_loss = _base(model).aux_loss()
            aux_loss.backward()
            aux_optimizer.step()

        pbar.set_postfix({
            "Loss": f"{out_criterion['loss'].item():.3f}",
            "Bpp": f"{out_criterion['bpp_loss'].item():.4f}",
            "Dw/Full": f"{out_criterion['d_w_over_full'].item():.2f}",
            "scale": f"{out_criterion['distortion_scale'].item():.3f}",
            "w_eff": f"{out_criterion['w_tgt_eff'].item():.4f}",
            "Empty": f"{out_criterion['empty_ratio'].item():.2f}",
            "alpha": f"{alphas[0]:.3g}/{alphas[1]:.3g}/{alphas[2]:.3g}",
            "attnR": f"{contribs[0]:.3g}/{contribs[1]:.3g}/{contribs[2]:.3g}",
        })


def test_epoch(epoch, test_dataloader, model, criterion):
    import torch
    import torchvision.transforms.functional as TF
    from tqdm import tqdm

    model.eval()
    device = next(model.parameters()).device

    total_loss = total_score_loss = total_bpp = total_mse_bg = total_mse_tgt = total_mse_all = total_aux = total_wtgt = 0.0
    total_d_full = total_d_w = total_d_norm = 0.0
    total_wtgt_median = total_n_tgt = total_empty_ratio = 0.0
    total_scale = total_d_w_over_full = total_w_bg_eff = total_w_tgt_eff = 0.0
    total_ratio_nonempty = total_r_eff_nonempty = total_r_eff_median_nonempty = 0.0
    total_alpha = [0.0, 0.0, 0.0]
    total_contrib = [0.0, 0.0, 0.0]
    count = 0

    pbar = tqdm(test_dataloader, desc=f"Test Epoch {epoch}", leave=False)

    with torch.no_grad():
        for img, mask in pbar:
            orig_h, orig_w = img.shape[2], img.shape[3]

            align = 128
            new_h = ((orig_h + align - 1) // align) * align
            new_w = ((orig_w + align - 1) // align) * align

            pad_h = new_h - orig_h
            pad_w = new_w - orig_w
            left = pad_w // 2
            top = pad_h // 2
            right = pad_w - left
            bottom = pad_h - top

            img_pad = TF.pad(img, (left, top, right, bottom), padding_mode="reflect")
            mask_pad = TF.pad(mask, (left, top, right, bottom),
                              padding_mode="constant", fill=0)
            img_pad, mask_pad = img_pad.to(device), mask_pad.to(device)

            out_net = model(img_pad)
            alphas, contribs = _cross_attention_log_values(out_net)

            x_hat = out_net["x_hat"][:, :, top:top + orig_h, left:left + orig_w]
            target = img[:, :, :orig_h, :orig_w].to(device)
            target_mask = mask_pad[:, :, top:top + orig_h, left:left + orig_w]

            likelihoods_cropped = {}
            for k, lik in out_net["likelihoods"].items():
                h_l, w_l = lik.shape[2], lik.shape[3]
                top_l = top * h_l // new_h
                left_l = left * w_l // new_w
                h_l_orig = orig_h * h_l // new_h
                w_l_orig = orig_w * w_l // new_w
                likelihoods_cropped[k] = lik[:, :,
                    top_l:top_l + h_l_orig, left_l:left_l + w_l_orig]

            out_cropped = {"x_hat": x_hat, "likelihoods": likelihoods_cropped}
            out_criterion = criterion(out_cropped, target, target_mask)

            total_loss += out_criterion["loss"].item()
            total_score_loss += out_criterion["score_loss"].item()
            total_bpp += out_criterion["bpp_loss"].item()
            total_mse_bg += out_criterion["mse_bg"].item()
            total_mse_tgt += out_criterion["mse_tgt"].item()
            total_mse_all += ((x_hat - target) ** 2).mean().item()
            total_d_full += out_criterion["d_full"].item()
            total_d_w += out_criterion["d_w"].item()
            total_d_norm += out_criterion["d_norm"].item()
            total_scale += out_criterion["distortion_scale"].item()
            total_d_w_over_full += out_criterion["d_w_over_full"].item()
            total_w_bg_eff += out_criterion["w_bg_eff"].item()
            total_w_tgt_eff += out_criterion["w_tgt_eff"].item()
            total_ratio_nonempty += out_criterion["ratio_nonempty"].item()
            total_r_eff_nonempty += out_criterion["r_eff_nonempty"].item()
            total_r_eff_median_nonempty += out_criterion["r_eff_median_nonempty"].item()
            total_wtgt += out_criterion["w_tgt"].item()
            total_wtgt_median += out_criterion["w_tgt_median"].item()
            total_n_tgt += out_criterion["n_tgt_mean"].item()
            total_empty_ratio += out_criterion["empty_ratio"].item()
            for i in range(3):
                total_alpha[i] += alphas[i]
                total_contrib[i] += contribs[i]
            total_aux += _base(model).aux_loss().item()
            count += 1

    n = max(count, 1)
    avg_psnr = (10 * math.log10(1.0 / (total_mse_all / n))
                if total_mse_all > 0 else 100.0)

    print(
        f"[Test Epoch {epoch}] "
        f"Loss: {total_loss / n:.3f} | Score: {total_score_loss / n:.3f} | "
        f"Bpp: {total_bpp / n:.4f} | "
        f"MSE-bg: {total_mse_bg / n:.6f} | MSE-tgt: {total_mse_tgt / n:.6f} | "
        f"Dfull: {total_d_full / n:.6f} | Dw: {total_d_w / n:.6f} | "
        f"Dnorm: {total_d_norm / n:.6f} | "
        f"Dw/Full: {total_d_w_over_full / n:.3f} | scale: {total_scale / n:.3f} | "
        f"w_tgt: {total_wtgt / n:.3f} | w_med: {total_wtgt_median / n:.3f} | "
        f"w_bg_eff: {total_w_bg_eff / n:.5f} | w_tgt_eff: {total_w_tgt_eff / n:.5f} | "
        f"ratio_ne: {total_ratio_nonempty / n:.3f} | r_eff_ne: {total_r_eff_nonempty / n:.3f} | "
        f"r_eff_med_ne: {total_r_eff_median_nonempty / n:.3f} | "
        f"Ntgt: {total_n_tgt / n:.1f} | Empty: {total_empty_ratio / n:.2f} | "
        f"alpha: {total_alpha[0] / n:.4g}/{total_alpha[1] / n:.4g}/{total_alpha[2] / n:.4g} | "
        f"attnR: {total_contrib[0] / n:.4g}/{total_contrib[1] / n:.4g}/{total_contrib[2] / n:.4g} | "
        f"PSNR: {avg_psnr:.2f} dB | "
        f"Aux: {total_aux / n:.3f}"
    )
    return total_loss / n, total_score_loss / n


def save_checkpoint(state, is_best, save_dir, lmbda_bg, model_name="flic6"):
    import torch

    os.makedirs(save_dir, exist_ok=True)
    name = f"checkpoint_stage2_{model_name}_lambda_{lmbda_bg}.pth.tar"
    torch.save(state, os.path.join(save_dir, name))
    if is_best:
        best = f"model_stage2_{model_name}_best_lambda_{lmbda_bg}.pth.tar"
        torch.save(state, os.path.join(save_dir, best))
        print(f"[STAGE2] New best -> {save_dir}/{best}")
