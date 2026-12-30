#!/usr/bin/env bash
# One historical ROI student or one stop head per invocation.
set -euo pipefail
export WORK=$PWD/roi-markov-1227/g32-v1
export RP=$WORK/code/prototypes
export CE_STRICT=0 CE_THREADS=2
S=$RP/roi_markov
export PYTHONPATH="$S:$RP/roi_joint:$RP/roi_policy_v1:$PYTHONPATH"
kind=$1
endpoint=$2
shift 2
case "$kind" in
    aligned|guided|state|joint)
        python3 -u "$S/fit.py" --cache "$WORK/encoded" --soft "$WORK/soft" --kind "$kind" --validation "$WORK/r0" --out "$O/fit" --seed 1729 "$@"
        weights="$O/fit/$endpoint.pt"
        ;;
    stop)
        python3 -u "$S/fit_endpoints.py" --out "$O/fit" --seed 1729 --epochs 60 "$@"
        weights="$O/fit/$endpoint.pt"
        ;;
    eval)
        weights=$endpoint
        ;;
    *) exit 2 ;;
esac
python3 -u "$N/code/roi_eval.py" --weights "$weights" --steps 32

