#!/usr/bin/env bash
# Two predeclared repetitions. Identical data, model, loss and stopping criterion.
set -euo pipefail
umask 077
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA=${DATA:-/FLIC/distill-z1}
PYTHON=${PYTHON:-python}
OUT=${OUT:-"$DATA/roi-distill-1227/run-01"}
export CE_L_CKPT=${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}
export PYTHONDONTWRITEBYTECODE=1
export CE_STRICT=0
export CE_THREADS=2
export PYTHONPATH="$DATA/deps${PYTHONPATH:+:$PYTHONPATH}"
cd "$DATA"
mkdir -p "$OUT/repeats"
for seed in 2718 3141; do
    run="$OUT/repeats/$seed"
    if [[ "${1:-both}" != eval ]]; then
        [[ ! -e "$run" ]]
        "$PYTHON" -u "$SCRIPTS/train_bc.py" --cache "$OUT/encoded" --out "$run" --seed "$seed" \
            --epochs 32 --batch 24 --lr .002
    fi
    "$PYTHON" -u "$SCRIPTS/imitate_check.py" --cache "$OUT/encoded" --run "$run" --group hold \
        --out "$run/imitation.json"
done
if [[ "${1:-both}" != fit ]]; then
    "$PYTHON" -u "$SCRIPTS/eval_frames.py" --group hold --out "$OUT/repeats/frames-hold" \
        --weights "S2718=$OUT/repeats/2718/chosen.pt" "S3141=$OUT/repeats/3141/chosen.pt" \
        --steps 1 4 8 16 32
fi
