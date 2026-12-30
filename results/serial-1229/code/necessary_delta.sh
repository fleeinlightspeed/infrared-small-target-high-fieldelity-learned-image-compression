#!/usr/bin/env bash
set -euo pipefail
actor="$N/runs/M07"
python3 - "$C/compact.json" "$actor/manifest.json" "$actor/fit/final.pt" <<'PY'
from pathlib import Path
import json,sys,hashlib
a,b,w=map(Path,sys.argv[1:])
old,cur=[json.loads(f.read_text()) for f in (a,b)]
assert len(old)==len(cur)==3
for x,y in zip(old,cur):
    if x['name']=='R4':
        assert y['weights']==str(w)
        assert y['weights_sha256']==hashlib.sha256(w.read_bytes()).hexdigest()=='40a5f6af9785a680cf4761508d5b7151398b6d3a76ebc6492d92bad036563a61'
        x.update(weights=y['weights'],weights_sha256=y['weights_sha256'])
    assert x==y
print('only R4 actor changed',flush=True)
PY
python3 -u "$C/ops/fit_reduced_delta.py" --config "$actor/manifest.json" --out "$O/fit"
python3 -u "$N/code/evaluate.py" --weights "$actor/fit/final.pt" --delta "$O/fit/delta.pt"
