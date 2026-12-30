"""FTIC-L encoder adapter. The existing FLX1 decoder needs no policy weights."""
from dataclasses import dataclass

import torch

from unified_policy import CHANNELS, Inputs, apply, check_steps, choose


def luma(image):
    return (.299 * image[:, :1] + .587 * image[:, 1:2] + .114 * image[:, 2:3]) * 255.


def symbol_bits(net, q, mu, sigma):
    return -net._likelihood(q, sigma, mu).clamp_min(1 / 65536).log2()


@torch.no_grad()
def prepare(model, image, core, box):
    """Return policy inputs, hyperlatent and frozen hyperprior context separately."""
    if model.name != "L" or image.shape != (1, 3, 256, 256):
        raise ValueError("expected one 256x256 FTIC-L RGB input")
    if core.shape != (1, 1, 256, 256) or box.shape != core.shape:
        raise ValueError("expected a predicted mask and its expanded box")
    y, z = model.enc(image, box)
    if y.shape != (1, CHANNELS, 16, 16):
        raise ValueError("unexpected FTIC-L latent")
    q0, z = y.round(), z.round()
    net = model.net
    zh = z + model.med
    h = torch.cat((net.h_mean_s(zh), net.h_scale_s(zh)), 1)
    mu, sigma, corr = net.tca(h, q0)
    values = torch.cat((q0, q0 - 1, q0 + 1))
    bits = symbol_bits(net, values, mu, sigma)
    x = Inputs(luma(image), core.float(), box.float(), y, q0, mu, sigma,
               .5 * corr.tanh(), bits)
    return x, z, h


@dataclass
class Encoding:
    baseline: bytes
    packet: bytes
    q0: torch.Tensor
    q: torch.Tensor
    z: torch.Tensor
    actions: list[int]  # attempted edits, including those of a rejected trial
    calls: int
    trial_bytes: int
    reason: str

    @property
    def edits(self):
        return len(self.actions) if self.reason == "accepted" else 0


def _forbid_synthesis(*args):
    raise RuntimeError("FTIC synthesis is forbidden during unified encoding")


@torch.no_grad()
def encode(model, coder, policy, image, core, box, steps=32):
    """Exactly one baseline, at most one extra encode and no synthesis."""
    check_steps(steps)
    if coder.m is not model or policy.training:
        raise ValueError("use a matching coder and policy.eval()")
    hook = model.net.g_s.register_forward_pre_hook(_forbid_synthesis)
    try:
        x, z, _ = prepare(model, image, core, box)
        q = x.q0
        original = coder.encode(q, z)
        if original[:4] != b"FLX1":
            raise ValueError("invalid baseline frame")
        calls, actions = 0, []
        reason = "empty_roi"
        if x.core.any():
            reason = "stop"
            for _ in range(steps):
                pred = policy(x, q, steps)
                calls += 1
                action = choose(pred, sample=False)
                code = int(action.item())
                if code == 0:
                    break
                actions.append(code)
                q = apply(q, action)
        length = 0
        packet = original
        if actions:
            changes = (q - x.q0).abs()
            if int(changes.count_nonzero()) != len(actions) or changes.max() != 1:
                raise RuntimeError("invalid or repeated edit")
            trial = coder.encode(q, z)
            if trial[:4] != b"FLX1":
                raise ValueError("invalid trial frame")
            length = len(trial)
            if length <= len(original):
                packet, reason = trial, "accepted"
            else:
                q, reason = x.q0, "oversize"
        return Encoding(original, packet, x.q0, q, z, actions, calls, length, reason)
    finally:
        hook.remove()
