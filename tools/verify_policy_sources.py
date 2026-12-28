"""Check the archived FTIC-L policy sources without a GPU or private assets.

Use --cpu to also run the synthetic regression suites in the codec environment.
This checks the implementation, not PSNR or the contents of private bitstreams.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "experiments/code-editing"
ROI = CODE / "prototypes"
DYNAMIC = ROOT / "results/dynamic-1227"
STOP = ROI / "roi_epoch_stop"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"SHA-256 mismatch for {path}: {actual}")


def check_sources():
    # The dynamic test run recorded basenames. Only search its source directories.
    dynamic = read(DYNAMIC / "sources.json")
    files = {}
    for folder in ("src", "ops", "lib"):
        for path in (CODE / folder).rglob("*.py"):
            files.setdefault(path.name, []).append(path)
    for name, expected in dynamic.items():
        matches = files.get(name, [])
        require(len(matches) == 1, f"Expected one source for {name}, found {matches}")
        check_hash(matches[0], expected)
    dagger = read(CODE / "refs/roi_sources.json")
    for name, expected in dagger.items():
        check_hash(ROI / name, expected)
    for name, expected in read(STOP / "source.json").items():
        check_hash(STOP / name, expected)
    fixed = read(STOP / "protocol.json")
    check_hash(STOP / "fixed.py", fixed["source"])
    check_hash(STOP / "plan.json", fixed["original"])
    print(f"Matched {len(dynamic)} dynamic sources, {len(dagger)} imitation sources "
          "and all three STOP scripts.")


def check_protocols():
    for alias, original in (("frozen.json", "overnight-1227/frozen.json"),
                            ("split.json", "seq32/split.json")):
        require((CODE / "refs" / alias).read_bytes() == (ROOT / "results" / original).read_bytes(),
                f"Inconsistent teacher reference: {alias}")
    split = read(CODE / "refs/split.json")
    names = split["train"] + split["val"]
    train = (CODE / "inputs/train.txt").read_text().splitlines()
    test = (CODE / "inputs/test.txt").read_text().splitlines()
    require(len(split["train"]) == 647 and len(split["val"]) == 16, "Unexpected split")
    require(len(set(names)) == 663 and set(names) == set(train), "Training IDs differ")
    require(len(set(test)) == 664 and set(names).isdisjoint(test), "Invalid test IDs")
    g32 = next(row for row in read(CODE / "refs/frozen.json") if row["name"] == "G32")
    teacher = g32["config"]
    require((teacher["steps"], teacher["refresh"], teacher["max_passes"]) == (32, 8, 4),
            "Unexpected G32 horizon")
    configs = read(DYNAMIC / "compact.json")
    require(configs == read(DYNAMIC / "frozen.json")[:3], "Compact configuration differs")
    budgets = [(row["name"], row["config"]["rounds"], row["config"]["steps"])
               for row in configs]
    require(budgets == [("S24", 1, 24), ("R2", 2, 32), ("R4", 4, 32)], "Unexpected budgets")
    for field in ("weights", "world_weights", "templates"):
        require(len({(c[field], c[field + "_sha256"]) for c in configs}) == 1,
                f"Inconsistent shared asset: {field}")
    plan = read(STOP / "plan.json")
    require(plan["primary"] == "N02E16" and plan["train_times"] == [30, 60, 120, 240],
            "Unexpected STOP experiment")
    print("G32, S24/R2/R4, N02E16 and the 663/664 train/test split match the frozen settings.")


def cpu_tests():
    # Limit discovery to synthetic tests. test28.py is the real GPU evaluation.
    ops = CODE / "ops"
    scripts = sorted(ops.glob("test_dynamic*.py")) + sorted(ops.glob("test_response*.py"))
    scripts += [ops / f"test_{name}.py" for name in ("rate", "seq_steps", "terminal", "trace_dynamic")]
    for folder in ("roi_policy_v1", "roi_joint", "roi_markov", "roi_overnight"):
        scripts.extend(sorted((ROI / folder).glob("test_*.py")))
    scripts.append(ROOT / "tools/test_dynamic_analysis.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2", CE_THREADS="2")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(CODE / "src"), env.get("PYTHONPATH")]))
    for path in scripts:
        print(f"Running {path.relative_to(ROOT)}", flush=True)
        subprocess.run([sys.executable, "-B", str(path)], cwd=ROOT, env=env, check=True)
    print(f"Passed {len(scripts)} CPU test scripts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Run synthetic tests using PyTorch")
    args = parser.parse_args()
    check_sources()
    check_protocols()
    if args.cpu:
        if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
            parser.error("Enable assertions before running the CPU tests")
        cpu_tests()
