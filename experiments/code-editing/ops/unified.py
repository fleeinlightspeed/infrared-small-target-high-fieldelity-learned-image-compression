"""A single explicit train, evaluate or encode job for the unified FTIC-L policy."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys
import zipfile

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unified_codec import encode, prepare
from unified_policy import Config, FORMAT, UnifiedPolicy, load_policy


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def names_for(split):
    from policy_data import partitions
    data = partitions()
    reference = json.loads((ROOT / "refs/split.json").read_text())
    if any(data[k] != reference[k] for k in ("train", "val")):
        raise ValueError("large/split.json disagrees with the frozen FTIC partition")
    return {"fit": data["train"][:583], "hold": data["train"][583:],
            "val": data["val"], "test": data["test"]}[split]


def run_info(args):
    from base import sha
    from codec_env import current
    sources = [Path(__file__), *(ROOT / "src" / name for name in
                                ("unified_policy.py", "unified_codec.py", "unified_train.py",
                                 "response_train.py", "policy_metrics.py"))]
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    return dict(args=args, runtime=current(),
                sources={p.name: sha(p.read_bytes()) for p in sources})


def train(a):
    from base import DEVICE, Model
    from policy_data import label, train_images, train_labels
    from unified_train import collect, update

    if a.group < 2 or a.chunk < 1 or a.batches < 1 or a.lr <= 0 or a.passes < 1:
        raise ValueError("need group >= 2, positive batches, passes, chunk and learning rate")
    names = names_for("fit")
    db, masks = train_images(), train_labels(a.masks)
    names = [name for name in names if db.cores[name]]
    if not names:
        raise ValueError("no training image has a predicted target")
    model = Model("L")
    torch.manual_seed(a.seed)
    rng = torch.Generator().manual_seed(a.seed)
    policy = UnifiedPolicy(Config(a.width, a.depth)).to(DEVICE)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=.01)
    info = dict(run_info(a), parameters=sum(p.numel() for p in policy.parameters()),
                training_names=names)
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "config.json", info)
    order = []
    with (a.out / "training.jsonl").open("x") as log:
        for i in range(1, a.batches + 1):
            if not order:
                order = torch.randperm(len(names), generator=rng).tolist()[::-1]
            name = names[order.pop()]
            x, _, h = prepare(model, *db.read([name]))
            batch = collect(policy, model.net, h, x, label(masks, name),
                            steps=a.steps, group=a.group, chunk=a.chunk)
            stats = update(policy, optimizer, x, batch, chunk=a.chunk, passes=a.passes,
                           residual_weight=a.residual_weight, rate_weight=a.rate_weight)
            line = json.dumps(dict(batch=i, name=name, updates=i * a.passes, **stats),
                              allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            del batch
    torch.save(dict(format=FORMAT, config=asdict(policy.config), policy=policy.state_dict(),
                    steps=a.steps, updates=a.batches * a.passes), a.out / "final.pt")


def diagnostics(result):
    return dict(calls=result.calls, actions=result.actions, edits=result.edits,
                reason=result.reason, baseline_bytes=len(result.baseline),
                trial_bytes=result.trial_bytes, delivery_bytes=len(result.packet),
                reconstructions=0)


@torch.no_grad()
def evaluate(a):
    from base import DEVICE, HERE, Images, Model, now, sha
    from pack import Coder
    from policy_data import label, train_images, train_labels
    from policy_metrics import aggregate, check_frame, score

    names = names_for(a.split)
    if a.limit is not None:
        if not 1 <= a.limit <= len(names):
            raise ValueError("limit outside evaluation partition")
        names = names[:a.limit]
    if a.split == "test":
        db, masks = Images(), zipfile.ZipFile(HERE / "inputs/gt.zip")
    else:
        db, masks = train_images(), train_labels(a.masks)
    model, policy = Model("L"), load_policy(a.weights, DEVICE)
    coder = Coder(model)
    a.out.mkdir(parents=True, exist_ok=False)
    frames = a.out / "frames"
    frames.mkdir()
    write_json(a.out / "config.json", dict(run_info(a), names=names,
                                           policy_sha256=sha(a.weights.read_bytes())))
    original, delivered = [], []
    for i, name in enumerate(names):
        image, core, box = db.read([name])
        start = now()
        result = encode(model, coder, policy, image, core, box, a.steps)
        elapsed = now() - start
        # The encoder has already chosen a file. Only now get labels and decode.
        gt = label(masks, name)
        if len(result.packet) > len(result.baseline):
            raise RuntimeError("per-image length cap exceeded")
        ref = check_frame(coder, result.baseline, result.q0, result.z)
        rec = ref if result.packet == result.baseline else check_frame(
            coder, result.packet, result.q, result.z)
        original.append(score(name, "L", image, core, gt, result.baseline, ref, 0))
        row = score(name, "unified", image, core, gt, result.packet, rec, result.edits)
        row.update(diagnostics(result), encoder_seconds=elapsed)
        delivered.append(row)
        for key, frame in (("L", result.baseline), ("unified", result.packet)):
            (frames / f"{i:04}_{key}.flx").write_bytes(frame)
    ref, out = aggregate(original), aggregate(delivered)
    gains = {key: out[key] - ref[key] if None not in (out[key], ref[key]) else None
             for key in ("target", "small", "bg", "full")}
    report = dict(baseline=ref, delivered=out, gain_db=gains,
                  worse=sum(r["sse"] > b["sse"] for b, r in zip(original, delivered)),
                  fallback=sum(r["reason"] == "oversize" for r in delivered),
                  mean_encoder_ms=1000 * sum(r["encoder_seconds"] for r in delivered) / len(names))
    write_json(a.out / "rows.json", original + delivered)
    write_json(a.out / "summary.json", report)
    print(json.dumps(report, allow_nan=False))


@torch.no_grad()
def encode_image(a):
    import numpy as np
    from PIL import Image
    from base import DEVICE, Model
    from dynamic_infer import from_mask, read_pixels
    from pack import Coder

    image = read_pixels(a.image.read_bytes())
    with Image.open(a.prediction) as im:
        core, box = from_mask(np.array(im.convert("L")))
    model = Model("L")
    result = encode(model, Coder(model), load_policy(a.weights, DEVICE), image, core, box, a.steps)
    with a.out.open("xb") as f:
        f.write(result.packet)
    print(json.dumps(diagnostics(result)))


def main():
    if not __debug__:
        raise RuntimeError("the FTIC validation code requires Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="job", required=True)
    fit = commands.add_parser("train")
    test = commands.add_parser("evaluate")
    single = commands.add_parser("encode")
    for cmd in (fit, test, single):
        cmd.add_argument("--steps", type=int, choices=range(1, 33), default=32, metavar="1..32")
        cmd.add_argument("--out", type=Path, required=True)
    for cmd in (test, single):
        cmd.add_argument("--weights", type=Path, required=True)
    for cmd in (fit, test):
        cmd.add_argument("--masks", type=Path, default=Path("overnight-1227/masks"))
    fit.add_argument("--batches", type=int, required=True, help="one image group per batch")
    fit.add_argument("--group", type=int, default=32)
    fit.add_argument("--chunk", type=int, default=8)
    fit.add_argument("--passes", type=int, default=2)
    fit.add_argument("--width", type=int, default=128)
    fit.add_argument("--depth", type=int, default=6)
    fit.add_argument("--lr", type=float, default=.0001)
    fit.add_argument("--seed", type=int, default=1729)
    fit.add_argument("--residual-weight", type=float, default=.1)
    fit.add_argument("--rate-weight", type=float, default=.05)
    test.add_argument("--split", choices=("hold", "val", "test"), default="hold")
    test.add_argument("--limit", type=int)
    single.add_argument("--image", type=Path, required=True)
    single.add_argument("--prediction", type=Path, required=True)
    a = p.parse_args()
    {"train": train, "evaluate": evaluate, "encode": encode_image}[a.job](a)


if __name__ == "__main__":
    main()
