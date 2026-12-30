#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/necessary_actor.py" --objective linear --epochs 46 --seed 1729 --freeze "$1"
python3 - "$N/runs/M07/fit" "$O/fit" <<'PY'
from pathlib import Path
import json,sys
old,new=map(Path,sys.argv[1:])
read=lambda p:json.loads(p.read_text())
a,b=[read(d/'config.json') for d in [old,new]]
for key in 'init_tensor_sha fit hold split bank batch lr weight_decay passes reward group discount'.split():
    assert a[key]==b[key],key
assert a['trainable']>b['trainable']
assert read(old/'orders.json')==read(new/'orders.json')
logs=lambda path:[json.loads(r) for r in (path/'metrics.jsonl').read_text().splitlines()]
p,q=logs(old),logs(new)
assert len(p)==len(q)==47 and q[-1]['updates']==3374
assert all(x['order_sha']==y['order_sha'] and x['updates']==y['updates'] for x,y in zip(p,q))
assert q[0]['tensor_sha']==p[0]['tensor_sha']
print('matched inputs, starting parameters, all epoch orders and updates',b['trainable'], flush=True)
PY
python3 -u "$N/code/evaluate.py" --weights "$O/fit/final.pt"
