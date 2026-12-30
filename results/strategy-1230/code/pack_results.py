"""Produce a portable offline verification archive without training inputs or caches."""
from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
S = ROOT.parent / "serial-1229"
ARMS = ["E1", "E2", "E3W", "E3D", "E3DW"]


def inventory():
    files = {f for f in ROOT.iterdir() if f.is_file() and f.suffix in
             {".csv", ".log", ".json", ".md", ".png", ".svg"}}
    for p in (ROOT / "code").iterdir():
        if p.is_file() and p.suffix in {".sh", ".py"}:
            files.add(p)
    for name in ("coverage.json", "config.json", "hashes.json"):
        files.add(ROOT / "additional" / name)
    checks = sorted(p.name for p in (ROOT / "runs").glob("*_check_*") if p.is_dir())
    for name in ARMS + [k+"_eval" for k in ARMS] + checks + ["More"]:
        folder = ROOT / "runs" / name
        assert (folder / "status").read_text().strip() == ("1" if name in checks else "0")
        for p in folder.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix == ".pt":
                assert p.parent.name == "fit" and (p.name.startswith("epoch_") or p.name == "final.pt")
            elif p.name not in {"start", "end", "status", "command", "pid"}:
                assert p.suffix in {".flx", ".log", ".json", ".jsonl", ".py"}, p
            files.add(p)
    for name in ("TRAIN_DIRECT.md","TRAIN_RESULTS.md","code/train_direct.py","code/collect_dynamic.py","code/report.py",
                 "code/env.sh","code/cache_audit.py","runs/K02/fit/progress.jsonl","runs/K02/fit/final.pt",
                 "runs/M07/fit/orders.json","runs/M07/fit/metrics.jsonl","runs/M07/fit/epoch_000.pt","runs/M07/fit/config.json",
                 "runs/M07/fit/final.pt","runs/M07/suite.json","runs/M07/manifest.json"):
        files.add(S / name)
    for arm,split in (("M07","hold"),("CM07","test")):
        folder = S / "runs" / arm
        files.add(folder / "status")
        files.update(f for f in (folder / split).rglob("*") if f.suffix in {".json", ".flx"})
    src = PROJECT / "experiments/code-editing"
    for key in ("external_dynamic", "live_response", "eval_reduced_dynamic"):
        files.add(src / "ops" / (key+".py"))
    for key in ("base","pack","reduced_proxy","reduced_gain","dynamic_train","dynamic_policy","response_train","response_policy","dynamic_graph",
                "edit_world","policy_metrics","policy_data","reduced_dynamic","reduced_roi","reduced_delta",
                "dynamic_geometry","dynamic_spatial","dynamic_rounds","dynamic_codec","dynamic_cache",
                "action_bank","template_world","impulse","dynamic_feedback"):
        files.add(src / "src" / (key+".py"))
    for key in ("flic","tca"):
        files.add(src / "lib/models" / (key+".py"))
    assert all(f.is_file() and not f.is_symlink() and PROJECT in f.resolve().parents for f in files)
    assert all((ROOT/(a+".json")).is_file() for a in ARMS)
    return {str(f.relative_to(PROJECT)):f for f in sorted(files)}


def package():
    target = ROOT / "strategy-1230-results.zip"
    files = inventory()
    hashes = {}
    tmp = target.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name,file in files.items():
            data = file.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("SHA256SUMS", "".join(f"{h}  {k}\n" for k,h in hashes.items()))
    with zipfile.ZipFile(tmp, "r") as z:
        assert set(z.namelist()) == set(hashes) | {"SHA256SUMS"}
        assert z.testzip() is None
        for name,h in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    tmp.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".zip.sha256").write_text(digest + "  " + target.name + "\n")
    print(target.name, len(files), "files", target.stat().st_size, "bytes", digest)


if __name__ == "__main__":
    assert __debug__
    package()

