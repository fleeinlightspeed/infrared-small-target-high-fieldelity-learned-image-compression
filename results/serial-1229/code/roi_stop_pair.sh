#!/usr/bin/env bash
# Endpoints are policy-dependent. Never use endpoints of a different checkpoint.
set -euo pipefail
export WORK=$PWD/roi-markov-1227/g32-v1
export RP=$WORK/code/prototypes
export CE_STRICT=0 CE_THREADS=2
S=$RP/roi_markov
export PYTHONPATH="$S:$RP/roi_joint:$RP/roi_policy_v1:$PYTHONPATH"
case "$1" in
  R19) tag=aoffline; name=endpointsA ;;
  R22) tag=align2; name=endpoints ;;
  *) exit 33 ;;
esac
student="$N/runs/$1/fit/chosen.pt"
if cmp -s "$WORK/$tag/chosen.pt" "$student"; then
    data="$WORK/$name"
    echo "using original matching endpoints"
else
    data="$N/roi_ep_$(basename "$O")"
    echo "rebuilding on the new action weights"
    python3 -u "$S/collect_endpoints.py" --config "$WORK/code/refs/frozen.json" --cache "$WORK/encoded" --student "$student" --out "$data" --batch 8
fi
cp "$data/manifest.json" "$data/complete.json" "$O/"
sha256sum "$student" "$data/manifest.json" "$data"/{fit,val}.pt > "$O/lineage.sha256"
python3 -u "$S/fit_endpoints.py" --cache "$data" --student "$student" --out "$O/fit" --seed 1729 --epochs 60
python3 -u "$N/code/roi_eval.py" --weights "$O/fit/chosen.pt" --steps 32
