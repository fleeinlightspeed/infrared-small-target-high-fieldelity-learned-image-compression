#!/usr/bin/env bash
# Run from a complete project directory with its own src, lib and inputs (a symlink is fine).
# Existing data are read-only. No old run is modified by this script.
set -euo pipefail
umask 077
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=$(cd "$SCRIPTS/../.." && pwd)
DATA=${DATA:-/FLIC/distill-z1}
PYTHON=${PYTHON:-python}
MODE=${1:-development}
cd "$DATA"
if [[ "${CE_L_CKPT:-}" == '' && -f /FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt ]]; then
    export CE_L_CKPT=/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt
fi
export CE_THREADS=${CE_THREADS:-2}
export CE_STRICT=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$DATA/deps${PYTHONPATH:+:$PYTHONPATH}"
OUT=${OUT:-"$DATA/roi-distill-1227/run-01"}
mkdir -p "$OUT"
CONFIG=${CONFIG:-"$CODE/refs/frozen.json"}
REFERENCE=${REFERENCE:-"$CODE/refs/details.csv"}
HISTORY=${HISTORY:-"$DATA/overnight-1227/path_G32/path.csv"}
if [[ ! -f "$CONFIG" ]]; then CONFIG="$CODE/../../results/overnight-1227/frozen.json"; fi
if [[ ! -f "$REFERENCE" ]]; then REFERENCE="$CODE/../../results/overnight-1227/check-refresh/details.csv"; fi
if [[ ! -f "$HISTORY" && -f "$CODE/refs/path.csv" ]]; then HISTORY="$CODE/refs/path.csv"; fi
if [[ "$MODE" == check ]]; then
    "$PYTHON" -c 'import torch; print(torch.__version__,torch.cuda.is_available())'
    (cd "$SCRIPTS" && "$PYTHON" -m unittest test_policy test_distill && "$PYTHON" verify_feedback.py)
    "$PYTHON" "$SCRIPTS/collect_teacher.py" --help >/dev/null
    "$PYTHON" "$SCRIPTS/eval_frames.py" --help >/dev/null
    exit 0
fi
if [[ "$MODE" != development && "$MODE" != collect && "$MODE" != fit && "$MODE" != eval ]]; then
    echo 'Use check, collect, fit, eval or development' >&2
    exit 2
fi
if [[ "$MODE" == development || "$MODE" == collect ]]; then
    "$PYTHON" -u "$SCRIPTS/collect_teacher.py" --paths "$HISTORY" --config "$CONFIG" --reference "$REFERENCE" --out "$OUT/encoded" | tee -a "$OUT/collect.log"
fi
if [[ "$MODE" == development || "$MODE" == fit ]]; then
    if [[ -e "$OUT/student" ]]; then
        echo "Training output already exists. Use a new OUT or the eval stage." >&2
        exit 1
    fi
    "$PYTHON" -u "$SCRIPTS/train_bc.py" --cache "$OUT/encoded" --out "$OUT/student" --seed 1729 --epochs 32 --batch 24 --lr .002 | tee "$OUT/train.log"
fi
if [[ "$MODE" == development || "$MODE" == eval ]]; then
    "$PYTHON" -u "$SCRIPTS/imitate_check.py" --cache "$OUT/encoded" --run "$OUT/student" --group hold --out "$OUT/imitation.json" | tee -a "$OUT/eval.log"
    for group in val hold; do
        "$PYTHON" -u "$SCRIPTS/eval_frames.py" --group "$group" --out "$OUT/frames-$group" --weights "BC=$OUT/student/chosen.pt" "Init=$OUT/student/epoch_000.pt" --steps 1 4 8 16 32 | tee -a "$OUT/eval.log"
    done
    "$PYTHON" -u "$SCRIPTS/eval_frames.py" --group hold --out "$OUT/ablation" --weights "BC=$OUT/student/chosen.pt" --steps 8 32 --local-only | tee -a "$OUT/eval.log"
fi
