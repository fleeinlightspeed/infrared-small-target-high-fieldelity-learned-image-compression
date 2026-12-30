"""Recompute the shared M07 reference once per image, using only the checked-in CSV."""
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/code-editing"
SOURCE = ROOT / "results/strategy-1230/per_image.csv"


def verify(rows, names):
    fields = ("L_sse", "M07_sse", "L_bytes", "M07_bytes", "M07_edits", "M07_reason")
    by_name = {k: {} for k in names}
    arms = {"E1", "E2", "E3W", "E3D", "E3DW"}
    for r in rows:
        image = by_name[r["name"]]
        if r["arm"] in image:
            raise ValueError(f"duplicate arm for {r['name']}")
        image[r["arm"]] = tuple(r[k] for k in fields)
    baseline, delivered = [], []
    total = kept = worse = fallbacks = edits = full = 0
    for name, image in by_name.items():
        if image.keys() != arms or len(set(image.values())) != 1:
            raise ValueError(f"mismatched references for {name}")
        a, b, old, new, count, reason = image["E1"]
        if not 0 < int(new) <= int(old) or not 0 <= int(count) <= 32:
            raise ValueError(f"size or edit budget violated for {name}")
        if reason != "accepted" and (old != new or a != b or int(count)):
            raise ValueError(f"invalid fallback for {name}")
        baseline.append(float(a))
        delivered.append(float(b))
        total += int(old)
        kept += int(new)
        worse += float(b) > float(a)
        fallbacks += reason == "bytes"
        edits += int(count)
        full += int(count) == 32
    gain = 10 * math.log10(math.fsum(baseline) / math.fsum(delivered))
    return dict(images=len(names), target_gain_db=gain, worse=worse, byte_fallbacks=fallbacks,
                L_bytes=total, M07_bytes=kept, mean_edits=edits / len(names), full_32=full)


def main():
    names = dict(hold=json.loads((CODE / "refs/split.json").read_text())["train"][583:],
                 test=(CODE / "inputs/test.txt").read_text().splitlines())
    if len(set(names["hold"])) != 64 or len(set(names["test"])) != 664 or (
            set(names["hold"]) & set(names["test"])):
        raise ValueError("unexpected data split")
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    summary = {s: verify((r for r in rows if r["split"] == s), ns) for s, ns in names.items()}
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
