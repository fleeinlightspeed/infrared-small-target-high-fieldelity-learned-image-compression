#!/usr/bin/env bash
# Offline checks run after run_full.sh development. No training or model selection.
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
tag=${TAG:-BC}
for group in val hold; do
    "$PYTHON" -u "$SCRIPTS/audit_frames.py" --group "$group" --cache "$OUT/encoded" \
        --rows "$OUT/frames-$group/rows.json" --out "$OUT/audit-$group"
    "$PYTHON" "$SCRIPTS/report_frames.py" --input "$OUT/audit-$group/audit.json" --out "$OUT/audit-$group"
done
"$PYTHON" -u "$SCRIPTS/verify_packet.py" --weights "$OUT/student/chosen.pt" --tag "$tag" \
    --rows "$OUT/frames-val/rows.json" --out "$OUT/verified.json"
"$PYTHON" -u "$SCRIPTS/feedback_check.py" --weights "$OUT/student/chosen.pt" --cache "$OUT/encoded" \
    --out "$OUT/feedback.json"
