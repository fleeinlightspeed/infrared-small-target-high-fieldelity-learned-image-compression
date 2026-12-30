"""CPU checks for the full action space, sampled rewards and FLX1 boundary."""
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from response_train import advantages
from unified_codec import encode, prepare
from unified_policy import (Config, FORMAT, Prediction, UnifiedPolicy, apply, balance,
                            choose, load_policy, log_prob)
from unified_train import collect, measure, update


class Synthesis(nn.Module):
    def forward(self, q):
        v = F.interpolate(q.sum(1, keepdim=True), scale_factor=16)
        return (.51 + v / 255).expand(-1, 3, -1, -1)


class TinyFTIC(nn.Module):
    def __init__(self):
        super().__init__()
        self.h_mean_s = self.h_scale_s = nn.Identity()
        self.g_s = Synthesis()

    def tca(self, h, q):
        return q * 0, q * 0 + 1, q * .2

    def _likelihood(self, q, sigma, mu):
        return torch.exp2(-q.abs() - .01)


class Model:
    name = "L"
    med = 0

    def __init__(self):
        self.net = TinyFTIC()

    def enc(self, image, box):
        return torch.zeros(1, 320, 16, 16), torch.zeros(1, 192, 4, 4)


class Coder:
    def __init__(self, model, oversize=False):
        self.m, self.oversize = model, oversize
        self.frames = []

    def encode(self, q, z):
        self.frames.append(q.clone())
        return (b"FLX1orig" if len(self.frames) == 1 else
                b"FLX1longer" if self.oversize else b"FLX1edit")


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1729)
        self.model = Model()
        self.image = torch.full((1, 3, 256, 256), .5)
        core = torch.zeros_like(self.image[:, :1])
        core[:, :, :4, :4] = 1
        self.core = core
        self.inputs = self.image, core, F.max_pool2d(core, 13, 1, 6)
        self.x, _, self.h = prepare(self.model, *self.inputs)
        self.policy = UnifiedPolicy(Config(16, 1))
        self.n = self.x.q0.numel()

    def test_actions_and_joint_probability(self):
        q = self.x.q0.expand(5, -1, -1, -1)
        edited = apply(q, torch.tensor([0, 1, self.n, self.n + 1, 2 * self.n]))
        self.assertEqual(edited.flatten(1)[:, [0, -1]].tolist(),
                         [[0, 0], [-1, 0], [0, -1], [1, 0], [0, 1]])
        self.assertEqual(int(q.count_nonzero()), 0)
        pred = Prediction(torch.tensor([[.1, .7]]).expand(3, -1),
                          torch.tensor([.2, .2, .2]))
        probs = log_prob(pred, torch.arange(3)).exp()
        torch.testing.assert_close(probs.sum(), torch.tensor(1.))
        self.assertGreater(float(probs[2]), float(probs[1]))
        self.assertEqual(choose(pred, sample=False).tolist(), [0] * 3)

    def test_full_grid_and_skip_cost(self):
        q = apply(self.x.q0, torch.tensor([1]))
        pred = self.policy(self.x, q, 32)
        self.assertEqual(pred.edits.shape, (1, 163840))
        self.assertEqual((~pred.edits.isfinite()).nonzero()[:, 1].tolist(), [0, self.n])
        self.assertIsNone(pred.residual)
        self.assertIsNone(pred.rate)
        torch.testing.assert_close(balance(self.x, q), torch.tensor([7.56]), atol=1.e-4, rtol=0)
        twice = apply(q, torch.tensor([2]))
        torch.testing.assert_close(balance(self.x, twice) - balance(self.x, q), torch.ones(1))
        self.assertFalse(torch.equal(pred.edits, self.policy(self.x, self.x.q0, 32).edits))

    def test_encode_trial_and_revert(self):
        p = self.policy.eval()
        with torch.no_grad():
            p.stop[-1].bias.fill_(-40)
        for long in (True, False):
            coder = Coder(self.model, long)
            item = encode(self.model, coder, p, *self.inputs, 32)
            self.assertEqual(len(coder.frames), 2)
            self.assertEqual(item.calls, 32)
            self.assertEqual(item.edits, 0 if long else 32)
            self.assertEqual(item.packet, b"FLX1orig" if long else b"FLX1edit")
            self.assertEqual(int(item.q.count_nonzero()), item.edits)
            self.assertEqual(len({(k - 1) % self.n for k in item.actions}), 32)
            self.assertEqual(len(self.model.net.g_s._forward_pre_hooks), 0)

    def test_stop_empty_and_guard_cleanup(self):
        p = self.policy.eval()
        with torch.no_grad():
            p.stop[-1].bias.fill_(40)
        for empty in (False, True):
            coder = Coder(self.model)
            image, core, box = self.inputs
            item = encode(self.model, coder, p, image, core * (not empty), box)
            self.assertEqual(len(coder.frames), 1)
            self.assertEqual(item.calls, 0 if empty else 1)
            self.assertEqual(item.reason, "empty_roi" if empty else "stop")
        with patch.object(p, "forward", side_effect=lambda x, q, s: self.model.net.g_s(q)):
            with self.assertRaisesRegex(RuntimeError, "forbidden"):
                encode(self.model, Coder(self.model), p, *self.inputs)
        self.assertEqual(len(self.model.net.g_s._forward_pre_hooks), 0)
        with self.assertRaises(ValueError):
            encode(self.model, Coder(self.model), p, *self.inputs, 33)

    def test_on_policy_labels_masking_and_joint_gradients(self):
        actions = [torch.tensor([1, 0, self.n + 1]), torch.tensor([0, 2])]
        with patch("unified_train.choose", side_effect=actions):
            batch = collect(self.policy, self.model.net, self.h, self.x, self.core,
                            steps=2, group=3, chunk=1)
        self.assertEqual(batch.valid[:, 0].tolist(), [[True] * 3, [True, False, True]])
        self.assertEqual(batch.path[1].rows.tolist(), [0, 2])
        self.assertEqual(batch.path[1].q.flatten(1)[:, 0].tolist(), [-1., 1.])
        self.assertEqual(float(batch.rewards[1, 0, 0]), 0)
        self.assertEqual(float(batch.rewards[0, 0, 1]), 0)
        for step in batch.path:
            err, _ = measure(self.model.net, self.h, self.x, step.q, 1)
            torch.testing.assert_close(err, step.residual)
            pred = self.policy(self.x, step.q, 2)
            torch.testing.assert_close(log_prob(pred, step.action), step.old_logp)
        adv = advantages(batch, .9)
        self.assertEqual(float(adv[1, 0, 1]), 0)
        self.assertTrue(adv.isfinite().all())
        optimizer = torch.optim.AdamW(self.policy.parameters(), lr=.0001)
        stats = update(self.policy, optimizer, self.x, batch, chunk=2)
        self.assertEqual((stats["decisions"], stats["edits"], stats["stops"]), (5, 3, 2))
        for part in ("trunk", "edit", "stop", "residual", "rate"):
            grads = [p.grad for p in getattr(self.policy, part).parameters()]
            self.assertTrue(all(g is not None and g.isfinite().all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
        self.assertEqual(int(optimizer.state[self.policy.edit.weight]["step"]), 2)

    def test_stopping_group_and_checkpoint(self):
        with torch.no_grad():
            self.policy.stop[-1].bias.fill_(40)
        batch = collect(self.policy, self.model.net, self.h, self.x, self.core,
                        steps=4, group=2, chunk=1)
        self.assertEqual(len(batch.path), 1)
        stats = update(self.policy, torch.optim.AdamW(self.policy.parameters()),
                       self.x, batch, chunk=2)
        self.assertEqual((stats["edits"], stats["rate"], stats["reward"]), (0, 0., 0.))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            torch.save(dict(format=FORMAT, config=asdict(self.policy.config),
                            policy=self.policy.state_dict()), path)
            restored = load_policy(path, "cpu")
            self.assertFalse(restored.training)
            torch.testing.assert_close(self.policy(self.x, self.x.q0, 4).edits,
                                       restored(self.x, self.x.q0, 4).edits)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
