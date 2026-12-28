"""Synthetic test for the local report adapter. No training or private files."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import demo28
from markov import build
from shared28 import digest, write
from test_policy import toy


class DemoTest(unittest.TestCase):
    @torch.no_grad()
    def test_replay_and_mismatch(self):
        torch.set_num_threads(2)
        torch.manual_seed(1729)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = toy()
            path = root / "encoded/val/000056.pt"
            path.parent.mkdir(parents=True)
            torch.save(dict(image=source.image[0].expand(3, -1, -1).mul(255).byte(),
                            roi=source.roi[0].bool(), y=source.y[0],
                            mu=source.mu[0], sigma=source.sigma[0]), path)
            write(root / "encoded/labels.json",
                  {demo28.SAMPLE: dict(group="val", cache_sha=digest(path))})
            arch = dict(kind="prefix", base=dict(kind="aligned", width=24))
            model = build(arch)
            model.head.mlp[-1].weight.zero_()
            model.head.mlp[-1].bias.fill_(10.)
            weights = root / "reference/P.pt"
            weights.parent.mkdir()
            torch.save(dict(arch=arch, weights=model.state_dict()), weights)
            row = dict(name=demo28.SAMPLE, action_list=[], base_bytes=10,
                       trial_bytes=10, size=10, reason="stop")
            write(root / "val_P.json", dict(rows=[row]))
            with patch.object(demo28, "P_SHA", digest(weights)):
                output = demo28.data(root, [])
                self.assertEqual(output["mask"], [[128, 128]])
                self.assertTrue(output["image"].startswith("data:image/png;base64,"))
                self.assertTrue(output["models"]["P"]["matched"])
                self.assertEqual(output["models"]["P"]["sent"], 10)
                row["action_list"] = [[17, -1]]
                write(root / "val_P.json", dict(rows=[row]))
                mismatch = demo28.data(root, [])["models"]["P"]
                self.assertFalse(mismatch["matched"])
                self.assertNotIn("sent", mismatch)


if __name__ == "__main__":
    unittest.main()
