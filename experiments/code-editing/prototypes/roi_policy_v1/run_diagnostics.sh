#!/usr/bin/env bash
# Run after run_full.sh development, run_repeats.sh and run_audit.sh, using the same OUT.
set -euo pipefail
umask 077
SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=$(cd "$SCRIPTS/../.." && pwd)
DATA=${DATA:-/FLIC/distill-z1}
PYTHON=${PYTHON:-python}
OUT=${OUT:-"$DATA/roi-distill-1227/run-01"}
REFS=${REFS:-"$CODE/refs"}
export CE_L_CKPT=${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}
export CE_THREADS=2
export CE_STRICT=0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$DATA/deps${PYTHONPATH:+:$PYTHONPATH}"
cd "$DATA"
(
    cd "$SCRIPTS"
    "$PYTHON" -m unittest test_policy test_distill test_audit test_guidance
)
"$PYTHON" -u "$SCRIPTS/conditional.py" --cache "$OUT/encoded" --weights "BC=$OUT/student/chosen.pt" \
    "S2718=$OUT/repeats/2718/chosen.pt" "S3141=$OUT/repeats/3141/chosen.pt" --out "$OUT/conditional.json"
"$PYTHON" -u "$SCRIPTS/teacher_hints.py" --cache "$OUT/encoded" --weights "$OUT/student/chosen.pt" \
    --rows "$OUT/frames-hold/rows.json" --out "$OUT/hints"
"$PYTHON" -u "$SCRIPTS/address_check.py" --cache "$OUT/encoded" --weights "$OUT/student/chosen.pt" \
    --hints "$OUT/hints/audit.json" --out "$OUT/hints/address.json"
"$PYTHON" -u "$SCRIPTS/time_encoder.py" --rows "$OUT/frames-hold/rows.json" \
    --weights "$OUT/student/chosen.pt" --out "$OUT/timing.json"
"$PYTHON" -u "$SCRIPTS/trace_teacher.py" --cache "$OUT/encoded" --config "$REFS/frozen.json" --out "$OUT/traces.json"
"$PYTHON" "$SCRIPTS/review_distillation.py" --run "$OUT" --refs "$REFS" --out "$OUT/study.json"
