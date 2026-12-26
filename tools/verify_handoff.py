"""Verify the committed text tables offline with only the Python standard library."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUTS = ROOT / "experiments" / "code-editing" / "inputs"
TRAIN = (INPUTS / "train.txt").read_text().splitlines()
TEST = (INPUTS / "test.txt").read_text().splitlines()
SCOPES = {"first32": TEST[:32], "remaining": TEST[32:], "all": TEST}

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))

def close(x, y):
    if not math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-8):
        raise AssertionError((x, y))

def psnr(sum_error, pixels):
    return 10 * math.log10(255 ** 2 * pixels / sum_error)

def unique(rows, keys):
    index = {tuple(row[k] for k in keys): row for row in rows}
    assert len(index) == len(rows)
    return index

def verify(folder):
    data = json.loads((folder / "filtered.json").read_text())
    assert data["images"] == len(TEST) == 664
    details = unique(read(folder / "details.csv"), ("name", "label"))
    by_image = unique(read(folder / "detectors_by_image.csv"), ("name", "label", "detector"))
    instances = defaultdict(list)
    for row in read(folder / "instances.csv"):
        instances[row["name"], row["label"]].append(row)
    tags = {row["label"] for row in details.values()}
    expected_tags = {"A", "Blind", "One", "Three", "Guided", "Block"}
    if data["matched"]:
        expected_tags.update({"Slim", "Aligned", "AlignedNet", "BudgetBlock"})
    if data.get("fold"):
        expected_tags.update({"Fold", "Center", "BudgetFold", "BudgetCenter"})
    assert tags == expected_tags
    assert len(details) == len(instances) == len(TEST) * len(tags)
    assert len(by_image) == 2 * len(details)
    assert len(data["comparisons"]) == len(read(folder / "comparisons.csv"))
    comp = unique(read(folder / "comparisons.csv"), ("scope", "label", "reference"))
    assert sum(int(details[name, "A"]["bytes"]) for name in TEST) == 570583
    for name in TEST:
        a = details[name, "A"]
        same = lambda t: details[name, t]
        for left, right in [("A", "Blind"), ("Three", "Guided"), ("Aligned", "AlignedNet"),
                            ("Fold", "Center"), ("BudgetFold", "BudgetCenter")]:
            if right in tags:
                assert same(left)["sha"] == same(right)["sha"]
        for left, right in [("Three", "Block"), ("Aligned", "BudgetBlock"), ("Three", "Fold"), ("Aligned", "BudgetFold")]:
            if right in tags:
                assert same(left)["bytes"] == same(right)["bytes"]
        ref = [(x["obj"], x["area"], x["hit"]) for x in instances[name, "A"]]
        for tag in tags:
            rows = instances[name, tag]
            assert ref == [(x["obj"], x["area"], x["hit"]) for x in rows]
            q = details[name, tag]
            assert len(rows) == int(q["object_count"])
            assert sum(int(x["area"]) for x in rows) == int(q["target_px"])
            close(sum(float(x["mse"]) * int(x["area"]) for x in rows), q["target_sse"])
            close(sum(float(x["mse"]) for x in rows), q["instance_mse_sum"])
            for group, picked in (("miss", [x for x in rows if x["hit"] == "0"]),
                                  ("small", [x for x in rows if int(x["area"]) <= 16])):
                assert len(picked) == int(q[group + "_count"])
                close(sum(float(x["mse"]) for x in picked), q[group + "_mse_sum"])
            assert int(q["bytes"]) > 0 and len(q["sha"]) == 64
            assert q["target_px"] == a["target_px"]
    for item in data["comparisons"]:
        scope, tag, ref = item["scope"], item["label"], item["reference"]
        saved = comp[scope, tag, ref]
        names = SCOPES[scope]
        def total(k, t=tag):
            return sum(float(details[n, t][k]) for n in names)
        count = len(names)
        pixels = total("target_px")
        area = 65536 * count
        size = total("bytes")
        calc = dict(n=count, objects=total("object_count"), target_px=pixels, bytes=size,
                    bpp=8 * size / area, rate_pct=100 * (size / total("bytes", ref) - 1),
                    target=psnr(total("target_sse"), pixels),
                    target_gain=10 * math.log10(total("target_sse", ref) / total("target_sse")),
                    instance=psnr(total("instance_mse_sum"), total("object_count")),
                    bg=psnr(total("bg_sse"), area-pixels),
                    full=psnr(total("bg_sse") + total("target_sse"), area))
        for k in ("small", "miss"):
            if total(k + "_count") and total(k + "_mse_sum"):
                calc[k + "_psnr"] = psnr(total(k + "_mse_sum"), total(k + "_count"))
        for k, v in calc.items():
            close(v, item[k])
            close(v, saved[k])
        if scope == "all":
            assert (pixels, total("object_count"), total("small_count"), total("miss_count")) == (28315,945,368,18)
            if ref == "A":
                print(f"{folder.name:12} {tag:15} {size:7.0f} B   {calc['bpp']:.6f} bpp   {calc['target']:.3f} dB   {calc['target_gain']:+.3f} dB")
    for item in read(folder / "detection.csv"):
        names = SCOPES[item["scope"]]
        rows = [by_image[n, item["label"], item["detector"]] for n in names]
        def det(k):
            return sum(int(r[k]) for r in rows)
        for k in ("tp", "fp", "fn", "covered", "matched", "false_count"):
            close(det(k), item[k])
        close(100 * det("tp") / (det("tp") + det("fp") + det("fn")), item["iou"])
        close(100 * det("matched") / det("nobj"), item["pd3"])
        close(det("false_px") * 1e6 / (len(names) * 65536), item["fa3"])
    side = unique(read(folder / "side.csv"), ("name", "mode", "profile"))
    for entry in data["overhead"]:
        selected = [side[name, entry["mode"], str(entry["profile"])] for name in TEST]
        for k in ("components", "anchors", "targets", "base", "bytes", "extra"):
            assert sum(int(r[k]) for r in selected) == entry[k]
    assert len(side) == len(TEST) * len(data["overhead"])
    for row in side.values():
        components = int(row["components"])
        add = int(row["extra"])
        assert add == int(row["bytes"]) - int(row["base"])
        assert add == 1 + components * (2 + int(row["profile"]))
        n = row["name"]
        matched = row["mode"].endswith("matched")
        tag = "Slim" if matched else "A"
        assert row["base"] == details[n, tag]["bytes"]
        if row["mode"].startswith("fold_"):
            key = "BudgetFold" if matched else "Fold"
        elif row["mode"].startswith("block_"):
            key = "BudgetBlock" if matched else "Block"
        else:
            key = "Aligned" if matched else ("Three" if int(row["profile"]) == 3 else "One")
        assert row["bytes"] == details[n, key]["bytes"]

def verify_optimization():
    """Reconstruct pooled PSNR from unrounded per-image dB values, grouped by method."""
    root = RESULTS / "codec"
    a = {row["name"]: row for row in read(RESULTS / "budget664/details.csv") if row["label"] == "A"}
    assert set(a) == set(TEST)
    expected = {"balle32", "direct32", "factor32", "joint32", "local32",
                "long32", "paired32", "simple32", "weights32", "combine32"}
    assert expected <= {p.parent.name for p in root.glob("*/summary.csv")}
    count = 0
    for p in sorted(root.glob("*/summary.csv")):
        if p.parent.name.startswith("combine"):
            continue
        samples = read(p.with_name("by_image.csv"))
        names = [r["name"] for r in samples]
        assert len(names) in (32, 664) and names == TEST[:len(names)]
        for r in samples:
            close(r["n_target_px"], a[r["name"]]["target_px"])
        px = sum(int(a[n]["target_px"]) for n in names)
        measurements = {}
        for row in read(p):
            k = row["label"]
            size = sum(int(x[k + "_bytes"]) for x in samples)
            sse = math.fsum(float(x["n_target_px"]) * 255**2 * 10**(-float(x[k + "_psnr"]) / 10)
                            for x in samples)
            assert k not in measurements
            measurements[k] = (size, psnr(sse, px))
        same_a = (sum(int(a[n]["bytes"]) for n in names), psnr(sum(float(a[n]["target_sse"]) for n in names), px))
        if "A" in measurements:
            for x, y in zip(measurements["A"], same_a):
                close(x, y)
        for name in ["summary.csv", "versus_A.csv"]:
            if not p.with_name(name).is_file():
                continue
            rows = read(p.with_name(name))
            values = dict(measurements)
            if name == "versus_A.csv":
                values["A"] = same_a
                assert rows[0]["label"] == "A"
            ref_size, ref_target = values[rows[0]["label"]]
            assert len(values) == len(rows) and set(values) == {r["label"] for r in rows}
            for row in rows:
                size, target = values[row["label"]]
                close(len(names), row["n"])
                close(px, row["target_px"])
                close(size, row["bytes"])
                close(8 * size / (len(names) * 65536), row["bpp"])
                close(target, row["target"])
                close(target - ref_target, row["target_gain"])
                close(100 * (size / ref_size - 1), row["rate_pct"])
        count += len(measurements)
    print(f"Verified {count} optimization rows from per-image sizes and target PSNR.")


def verify_selection():
    """Check the selected file for every image in the batch and joint comparisons."""
    root = RESULTS / "codec"
    def check(rows, record):
        def total(field):
            return math.fsum(float(r[field]) for r in rows)
        n = len(rows)
        assert n == int(record["n"])
        close(total("bytes"), record["bytes"])
        close(8 * total("bytes") / (65536 * n), record["bpp"])
        close(psnr(total("target_sse"), total("target_px")), record["target"])
        close(psnr(total("bg_sse"), 65536 * n - total("target_px")), record["bg"])
        close(psnr(total("instance_mse_sum"), total("object_count")), record["instance"])
    count = 0
    assert {"poolB", "poolLocal"} <= {p.parent.name for p in root.glob("pool*/budget.csv")}
    for p in sorted(root.glob("pool*/budget.csv")):
        streams = unique(read(p.with_name("decoded.csv")), ["name", "sha"])
        choices = unique(read(p.with_name("decisions.csv")), ["group", "name"])
        for row in read(p):
            rows = []
            for key in TEST[:int(row["n"])]:
                choice = choices[row["method"], key]
                stream = streams[key, choice["sha"]]
                close(stream["bytes"], choice["bytes"])
                rows.append(stream)
            check(rows, row)
            count += 1
    for p in sorted(root.glob("combine*/summary.csv")):
        choices = unique(read(p.with_name("by_image.csv")), ["label", "name"])
        for row in read(p):
            check([choices[row["label"], n] for n in SCOPES[row["scope"]]], row)
            count += 1
    print(f"Verified {count} pooled-budget and combined selection rows.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O so that assertions remain enabled.")
    assert len(TRAIN) == len(set(TRAIN)) == 663
    assert len(TEST) == len(set(TEST)) == 664 and set(TEST).isdisjoint(TRAIN)
    for path in [RESULTS / "sft_acdef/summary.csv", RESULTS / "PQ/summary.csv", RESULTS / "night/summary.csv"]:
        table = read(path)
        assert int(next(x for x in table if x["group"] == "A")["bytes"]) == 570581
        for r in table:
            close(int(r["bytes"]) * 8 / (664 * 65536), r["bpp"])
    for name in ("block664", "budget664", "phase664"):
        folder = RESULTS / name
        if name == "phase664" and not folder.exists():
            continue
        verify(folder)
    verify_optimization()
    verify_selection()
    print("OK. Checked split, counts, byte totals, reconstruction errors and detector totals.")
    print("Raw files and models are not loaded. Stored hashes are not a substitute for decoding.")
if __name__ == "__main__":
    main()
