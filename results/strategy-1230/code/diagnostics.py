"""Post-hoc checks of the actual sampling budget, byte returns and encoding work.
Does not select a model or re-run training. Run after analysis.py, using only CPU."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from analysis import ROOT, S, read, digest, save_csv, table, reference, vector, aligned
from report import verify

RUN = ROOT / "runs"
ORDER = ["E1", "E2", "E3W", "E3D", "E3DW"]


def run_times(folder):
    start, end = (datetime.fromisoformat((folder / f).read_text().strip().replace("Z", "+00:00"))
                  for f in ("start", "end"))
    assert start <= end and (folder / "status").read_text().strip() == "0"
    return start, end


def source_audit(arms):
    # Verify the local copies of the sources whose digests were recorded at run time.
    base = ROOT.parents[1] / "experiments/code-editing"
    roots = (ROOT / "code", S / "code", base / "src", base / "ops", base / "lib/models")
    files = {}
    for folder in roots:
        for path in folder.glob("*.py"):
            files.setdefault(path.name, []).append(path)
    configs = []
    for arm in arms:
        configs.append((RUN / arm / "fit/config.json", "fit_exact.py" if arm=="E1" else "fit_cached.py"))
        configs.extend((f, "") for f in sorted((RUN / (arm+"_eval")).glob("*/config.json")))
    if "E3D" in arms:
        configs.append((ROOT / "additional/config.json","collect_more.py"))
    checked = set()
    for path, main in configs:
        cfg = read(path)
        lib = cfg["sources"] if "sources" in cfg else cfg["code"]
        for module, sha in lib.items():
            name = main if module=="__main__" else (module if module.endswith(".py") else module.split(".")[-1]+".py")
            hits = [f for f in files.get(name,[]) if digest(f)==sha]
            assert hits, (path,module,sha)
            checked.add((str(hits[0].relative_to(ROOT.parents[1])),sha))
    save_csv(ROOT / "sources.csv", [dict(path=p,sha256=s) for p,s in sorted(checked)])


def census(arms):
    original = S / "runs/M07/fit"
    init = json.loads((original / "metrics.jsonl").read_text().splitlines()[0])
    contexts = read(ROOT / "contexts.json")
    selection = read(ROOT / "splits.json")
    base = read(RUN / "E1/fit/config.json")
    assert base["bank"] == contexts["bank"] and base["contexts"] == digest(ROOT / "contexts.json")
    ctl = read(RUN / "E1_eval/freeze.json")
    assert ctl["arms"][0]["sha256"] == digest(original / "final.pt") == digest(S / "runs/K02/fit/final.pt")
    init_sha = {48: init["sha"]}
    rows = []
    exposure = []
    last = None
    for arm in arms:
        folder = RUN / arm
        start, end = run_times(folder)
        es, ee = run_times(RUN / (arm + "_eval"))
        assert end <= es
        if last is not None:
            assert last <= start
        last = ee
        fit = folder / "fit"
        cfg = read(fit / "config.json")
        initial = digest(fit / "epoch_000.pt")
        assert initial == init_sha.setdefault(cfg["width"], initial)
        if cfg["width"] == 48:
            assert cfg["initial_tensor"] == init["tensor_sha"]
        assert cfg["reward"] == base["reward"] and cfg["schedule"] == digest(original / "orders.json")
        assert cfg["parameters"] == {48: 10983, 96: 35319}[cfg["width"]]
        assert digest(ROOT / "code" / ("fit_exact.py" if arm == "E1" else "fit_cached.py")) == cfg["code"]["__main__"]
        meta = read(RUN / (arm + "_eval") / "freeze.json")
        assert meta["code"] == digest(ROOT / "code/assess.py")
        assert meta["job"] == ctl["job"] and meta["options"] == ctl["options"]
        assert meta["arms"][0] == ctl["arms"][0]
        assert meta["arms"][1]["sha256"] == digest(fit / "final.pt")
        if arm == "E1":
            batches = [read(p) for p in sorted((fit / "batches").glob("*.json"))]
        else:
            batches = [json.loads(line) for line in (fit / "batches.jsonl").read_text().splitlines()]
        if arm == "E2":
            probe = read(fit / "initial_probe.json")
            assert probe["baseline_sha"] == read(RUN / "E1/fit/batches/0001.json")["actions_sha"]
            assert probe["first_total"] == probe["first_matches"] == 512 and probe["later_differ"] > 0
        counts = Counter(i for b in batches for i in b["images"])
        assert len(batches) == 1687 and len(counts) == cfg["fit"] and sum(counts.values()) == 26587
        assert all(np.all(np.isfinite(b["training"])) for b in batches)
        total = sum(len(b["images"]) * 32 for b in batches)
        moves = sum(round(len(b["images"]) * 32 * b["training"][3]) for b in batches)
        assert total == 850784
        if arm == "E1":
            assert moves == read(ROOT / "real_training.json")["edits"]
        sources = [("NUDT-SIRST", v) for v in contexts["files"]]
        if arm in ("E3D", "E3DW"):
            extra = ROOT / "additional"
            cs, ce = run_times(RUN / "More")
            assert run_times(RUN / "E3W_eval")[1] <= cs < ce <= start
            assert cfg["banks"] == [contexts["bank"], digest(extra / "hashes.json")]
            assert read(extra / "config.json")["selection"] == digest(ROOT / "splits.json")
            more = read(extra / "coverage.json")
            assert len(more) == len(selection["added"]) == 1023
            assert len(read(extra / "hashes.json")) == 1023
            for item, key in zip(more, selection["added"]):
                assert item["name"] == key.replace("_train/", "_")
                assert item["gt"] == selection["files"][key]["gt_pixels"]
                sources.append(("IRSTD-1K" if key.startswith("ir_") else "SIRST", item))
        if arm != "E1":
            assert [v["name"] for _, v in sources] == cfg["names"]
        assert len(sources) == len(counts)
        for dataset in dict.fromkeys(k for k, v in sources):
            subset = [(i, v) for i, (source, v) in enumerate(sources) if source == dataset]
            assert all(0 <= v["valid"] <= 144 for _, v in subset)
            exposure.append(dict(arm=arm, dataset=dataset, distinct=len(subset),
                                 repeated_inputs=sum(counts[i] for i, v in subset),
                                 no_candidate=sum(v["valid"] == 0 for _, v in subset),
                                 no_candidate_visits=sum(counts[i] for i, v in subset if v["valid"] == 0),
                                 valid_actions=sum(v["valid"] for _, v in subset)))
        rows.append(dict(arm=arm, params=cfg["parameters"], fit=cfg["fit"], inputs=sum(counts.values()),
                         uses_min=min(counts.values()), uses_max=max(counts.values()), trajectories=total,
                         edits=moves, mean_trajectory_edits=moves / total, updates=batches[-1]["updates"],
                         process_s=(end - start).total_seconds(), logged_s=batches[-1]["elapsed"],
                         peak_mib=max(b["peak_mib"] for b in batches), eval_process_s=(ee - es).total_seconds(),
                         start=start.isoformat(), end=ee.isoformat(), seed=cfg["seed"], init_sha=initial,
                         trained_sha=digest(fit / "final.pt")))
    save_csv(ROOT / "sampling.csv", exposure)
    save_csv(ROOT / "training.csv", rows)


def delivery(arms):
    cases = []
    coverage = []
    totals = []
    per_image = []
    seen = set()
    for name, split in (("M07","hold"), ("CM07","test")):
        verify(name, split, *reference(split))
    for arm in arms:
        for split in read(ROOT / (arm + ".json"))["splits"]:
            l, m = reference(split)
            a = table(RUN / (arm + "_eval") / split, arm)
            aligned(l, a)
            aligned(m, a)
            for who, group in (("M07", m), (arm, a)):
                if (who, split) in seen:
                    continue
                seen.add((who, split))
                mean = lambda key: sum(v.get(key, 0) for v in group) / len(group)
                assert all(v["size"] <= b["size"] and v["reconstructions"] == 0 for v, b in zip(group, l))
                assert all(v["edits"] <= v["attempted"] <= v["planned"] <= v["decisions"] <= 8 * v["passes"] <= 32
                           for v in group)
                assert all(v.get("joint_calls", 0) <= v["passes"] for v in group)
                assert all((v["reason"] in ("bytes", "accepted")) == (v["trial_bytes"] > 0) for v in group)
                actual = mean("passes") * (8 if who == "E2" else 1)
                useful = mean("decisions") if who == "E2" else mean("passes")
                if who != "M07":
                    assert mean("policy_forwards") == actual and mean("useful_forwards") == useful
                totals.append(dict(arm=who, split=split, n=len(group), passes=mean("passes"),
                    full_calls=actual, useful_calls=useful, decisions=mean("decisions"), planned=mean("planned"),
                    delta_calls=mean("joint_calls"), attempted=mean("attempted"), delivered=mean("edits"),
                    trials=sum(v["trial_bytes"] > 0 for v in group), byte_returns=sum(v["reason"] == "bytes" for v in group),
                    no_trial=sum(v["trial_bytes"] == 0 for v in group), saved_bytes=sum(b["size"]-v["size"] for v,b in zip(group,l)),
                    sse=sum(vector(group)), base_sse=sum(vector(l)), worse_than_L=int(sum(vector(group)>vector(l))),
                    no_hint=sum(v["predicted"] == 0 for v in group)))
            groups = defaultdict(list)
            for i, (x, y) in enumerate(zip(m, a)):
                groups[x["reason"], y["reason"]].append(i)
                base = l[i]
                per_image.append(dict(arm=arm, split=split, frame=i, name=x["name"], target_pixels=x["target"],
                         predicted_pixels=x["predicted"], objects=len(x["objects"]),
                         missed=sum(o["missed"] for o in x["objects"]),
                         L_sse=base["sse"], M07_sse=x["sse"], arm_sse=y["sse"],
                         sse_saved_vs_M07=x["sse"]-y["sse"],
                         gain_db=10*np.log10(base["sse"]/y["sse"]) if min(base["sse"],y["sse"])>0 else None,
                         delta_db=10*np.log10(x["sse"]/y["sse"]) if min(x["sse"],y["sse"])>0 else None,
                         L_bytes=base["size"], M07_bytes=x["size"], arm_bytes=y["size"],
                         M07_reason=x["reason"], arm_reason=y["reason"], M07_edits=x["edits"],
                         arm_edits=y["edits"], forward_calls=y["policy_forwards"], decisions=y["decisions"],
                         delta_calls=y.get("joint_calls",0), trial_bytes=y["trial_bytes"],
                         identical_to_M07=x["sha"]==y["sha"], encoder_ms=1000*y["seconds"],
                         relative_path=f"runs/{arm}_eval/{split}/frames/{i:04d}_{arm}.flx"))
            left = vector(m)
            right = vector(a)
            for (before, after), indexes in sorted(groups.items()):
                diff = left[indexes] - right[indexes]
                cases.append(dict(arm=arm, split=split, M07_reason=before, arm_reason=after,
                                  n=len(diff), wins=int(sum(diff>0)), ties=int(sum(diff==0)), losses=int(sum(diff<0)),
                                  sse_saved=float(diff.sum())))
            # Post-hoc decomposition only. "Overlap" means at least one pixel in
            # the detector core. The main statistic always contains all objects.
            objects = []
            for base, ref, cand in zip(l,m,a):
                assert len(base["objects"]) == len(ref["objects"]) == len(cand["objects"])
                for x,y,z in zip(base["objects"],ref["objects"],cand["objects"]):
                    assert all(x[k] == y[k] == z[k] for k in ("id","area","missed"))
                    objects.append((base["name"],x,y,z))
            mass = 0.
            for missed in (False, True):
                for small in (False, True):
                    part = [(n,x,y,z) for n,x,y,z in objects
                            if x["missed"] == missed and (not small or x["area"]<=16)]
                    if not part:
                        continue
                    terms = np.array([[o["sse"]/(o["area"] if small else 1.) for o in (x,y,z)]
                                      for _,x,y,z in part])
                    raw,ref,arm_sse = terms.sum(0)
                    if not small:
                        mass += ref-arm_sse
                    diffs = terms[:,1]-terms[:,2]
                    idx = np.argmax(np.abs(diffs))
                    coverage.append(dict(arm=arm,split=split,overlap="none" if missed else "any",
                               measure="sum_mse_area_le16" if small else "sum_sse_all_sizes",
                               objects=len(part),images=len({q[0] for q in part}),
                               L=raw,M07=ref,model=arm_sse,saved=ref-arm_sse,
                               delta_db=10*np.log10(ref/arm_sse) if min(ref,arm_sse)>0 else None,
                               max_abs_name=part[idx][0], max_abs_id=part[idx][1]["id"],
                               max_abs_signed_saving=diffs[idx]))
            assert abs(mass - (left-right).sum()) < 1.e-5
    save_csv(ROOT / "delivery.csv", totals)
    save_csv(ROOT / "reasons.csv", cases)
    save_csv(ROOT / "overlap.csv", coverage)
    save_csv(ROOT / "per_image.csv", per_image)


if __name__ == "__main__":
    assert __debug__
    arms = [arm for arm in ORDER if (ROOT / (arm + ".json")).is_file()]
    source_audit(arms)
    census(arms)
    delivery(arms)
    print("Sampling, training order, deployment and file checks passed for", *arms)

