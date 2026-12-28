"""Compatibility adapter for the archived analysis28 / chart28 example panel.

The server snapshot did not contain the original demo28 module. This adapter
uses the existing example28 CPU replay. It never selects checkpoints or computes
metrics. The local report contains the cached sample image, so keep it private.
"""
import base64
from io import BytesIO

from PIL import Image

from example28 import trace
from protocol28 import policy_path
from shared28 import P_SHA, digest, load, read

SAMPLE = "000056.png"  # Same validation example as package28.py.


def _sources(root, tags, rl):
    yield "P", root / "reference/P.pt", P_SHA, root / "val_P.json"
    for tag in tags:
        folder = root / tag
        selection = read(folder / "selection.json")
        epoch = selection["best"]
        yield (tag, policy_path(folder, epoch), selection["best_sha"],
               folder / "epochs" / f"epoch_{epoch:03d}.json")
    if rl:
        selected = read(root / "grpo/selection.json")["best"]
        folder = root / "grpo" / selected["trial"]
        block = selected["block"]
        yield ("GRPO", folder / f"block_{block:04d}.pt", selected["sha"],
               folder / f"validation_{block:04d}.json")


def data(root, tags, rl=False):
    cache = (root / "encoded/val" / SAMPLE).with_suffix(".pt")
    label = read(root / "encoded/labels.json")[SAMPLE]
    if label["group"] != "val" or digest(cache) != label["cache_sha"]:
        raise ValueError("Unexpected validation example")
    inputs = load(cache)
    image = Image.fromarray(inputs["image"].permute(1, 2, 0).contiguous().numpy())
    buf = BytesIO()
    image.save(buf, format="PNG")
    image_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    mask = inputs["roi"][0].nonzero().tolist()
    models = {}
    for tag, checkpoint, expected, report in _sources(root, tags, rl):
        if digest(checkpoint) != expected:
            raise ValueError(f"Unexpected checkpoint for {tag}")
        row, = [r for r in read(report)["rows"] if r["name"] == SAMPLE]
        steps = trace(checkpoint, cache, cap=32)
        actions = [[s["channel"] * 256 + s["row"] * 16 + s["col"], s["change"]]
                   for s in steps if s["action"] == "edit"]
        matched = actions == row["action_list"]
        entry = dict(steps=steps, matched=matched)
        # Never attribute a historical packet length to a different CPU path.
        if matched:
            entry.update(baseline=row["base_bytes"], trial=row["trial_bytes"],
                         sent=row["size"], reason=row["reason"])
        models[tag] = entry
    return dict(name=SAMPLE, image=image_url, mask=mask, models=models)
