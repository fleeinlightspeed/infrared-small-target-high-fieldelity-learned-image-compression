"""Optional end-to-end wiring check. Random weights, synthetic RGB, no private data.

Requires the repository's full CPU codec dependencies. Never reports image quality.
"""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from base import DEVICE, FrequencyAwareTransFormer, LowerBound, Model, augment
from pack import Coder
from policy_metrics import check_frame
from unified_codec import encode, prepare
from unified_policy import UnifiedPolicy
from unified_train import collect, update


class RandomBackbone(Model):
    """Use the actual FTIC-L transforms without touching the checkpoint loader."""
    def __init__(self):
        self.name = "L"
        self.net = FrequencyAwareTransFormer()
        augment(self.net, "D")
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.eb = self.net.entropy_bottleneck
        self.eb.update(force=True)
        self.med = self.eb._get_medians().unsqueeze(0)
        self.sbound = LowerBound(.01).to(DEVICE)
        self.ybound = LowerBound(1 / 65536).to(DEVICE)


class RecordedCoder(Coder):
    def __init__(self, model):
        super().__init__(model)
        self.frames = []

    def encode(self, q, z):
        data = super().encode(q, z)
        self.frames.append((data, q, z))
        return data


def run():
    if not __debug__:
        raise RuntimeError("this check requires assertions")
    torch.manual_seed(1729)
    model = RandomBackbone()
    image = torch.rand(1, 3, 256, 256, device=DEVICE)
    core = torch.zeros_like(image[:, :1])
    core[:, :, 50:54, 50:54] = 1
    box = F.max_pool2d(core, 13, 1, 6)
    x, _, h = prepare(model, image, core, box)
    policy = UnifiedPolicy().to(DEVICE)
    opt = torch.optim.AdamW(policy.parameters(), lr=.0001)
    batch = collect(policy, model.net, h, x, core, steps=2, group=2, chunk=2)
    stats = update(policy, opt, x, batch, chunk=2)
    assert int(opt.state[policy.edit.weight]["step"]) == 2
    assert all(p.grad is None for p in model.net.parameters())
    print("Synthetic group updated", stats["decisions"], flush=True)
    # Exercise the extra entropy encode even when the random policy would stop.
    with torch.no_grad():
        policy.stop[-1].bias.fill_(-40)
    coder = RecordedCoder(model)
    result = encode(model, coder, policy.eval(), image, core, box, steps=2)
    assert len(coder.frames) == 2 and len(result.actions) == 2
    assert len(result.packet) <= len(result.baseline)
    assert result.packet == min((item[0] for item in reversed(coder.frames)), key=len)
    for frame, q, z in coder.frames:
        decoded = check_frame(coder, frame, q, z)
        assert decoded.shape == image.shape and decoded.isfinite().all()
    print(json.dumps(dict(synthetic=True, device=DEVICE, decision_calls=result.calls,
                          parameters=sum(p.numel() for p in policy.parameters()),
                          checked_frames=len(coder.frames), reason=result.reason,
                          baseline=len(result.baseline), trial=result.trial_bytes,
                          delivered=len(result.packet))))


if __name__ == "__main__":
    run()
