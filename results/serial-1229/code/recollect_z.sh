#!/usr/bin/env bash
# Recollect one measurement family; keep the original trajectories read only.
set -euo pipefail
export PYTHONPATH="$PWD/z-pilot-1228:$PWD/$C/src:$PWD/deps"
case "$1" in
 raw)
   python3 -u z-pilot-1228/z_pilot_collect.py --config "$C/compact.json" --out "$O/raw"
   mkdir "$O/fit"
   python3 -c 'import json,os,pathlib,hashlib
out=pathlib.Path(os.environ["O"])
f={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((out/"raw").glob("*.pt"))}
assert len(f)==24
(out/"fit/digests.json").write_text(json.dumps(f,indent=1))'
   ;;
 values)
   python3 -u z-align-1228/z_align_collect.py "$N/runs/ZC1" "$O/values";;
 *) exit 2;;
esac
