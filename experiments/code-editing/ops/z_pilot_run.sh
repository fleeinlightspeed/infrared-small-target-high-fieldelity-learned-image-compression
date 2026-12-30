#!/usr/bin/env bash
# Run from an isolated directory with the existing private Bitahub data mounted.
set -euo pipefail
umask 077
PILOT="$(cd "$(dirname "$0")" && pwd)"
ROOT="${FTIC_DATA:-/FLIC/distill-z1}"
CODE="${FTIC_CODE:-$ROOT/r4-block-grpo-1228/code}"
OUTPUT="${1:?supply a new absolute result path}"
[[ "$OUTPUT" = /* ]]
export CE_L_CKPT="${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}"
export PYTHONPATH="$CODE/src:$ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
for FILE in "$CODE/src/balance.py" "$CODE/src/block_data.py" "$CODE/compact.json" \
        "$CODE/inputs/correction/train.zip" "$CODE/inputs/correction/train_predictions.z" \
        "$CE_L_CKPT" "$ROOT/large/split.json" "$ROOT/reduced-1228tex/gain/scaled.pt" \
        "$ROOT/reduced-1228tex/delta/delta.pt"; do
    [[ -f "$FILE" ]] || { echo "Missing $FILE" >&2; exit 2; }
done
mkdir -p "$OUTPUT"
if [[ -e "$OUTPUT/fit" ]]; then
    echo "A fit already exists. No new experiment started." >&2
    exit 2
fi
exec 9>"$OUTPUT/lock"
flock -n 9 || exit 3
if [[ -e "$OUTPUT/fit" ]]; then exit 2; fi
python3 -u "$PILOT/z_pilot_collect.py" --config "$CODE/compact.json" --out "$OUTPUT/raw"
python3 -u "$PILOT/z_pilot_eval.py" "$OUTPUT/raw" "$OUTPUT/fit"
python3 -u "$PILOT/z_pilot_eval.py" "$OUTPUT/raw" "$OUTPUT/checked" --replay "$OUTPUT/fit" > "$OUTPUT/replay.log"
for TABLE in summary.json states.csv hold.csv images.csv fit.json digests.json; do
    cmp "$OUTPUT/fit/$TABLE" "$OUTPUT/checked/$TABLE"
done
echo 'PASS: 24 inputs, one fit, frozen replay and byte-for-byte table check'
