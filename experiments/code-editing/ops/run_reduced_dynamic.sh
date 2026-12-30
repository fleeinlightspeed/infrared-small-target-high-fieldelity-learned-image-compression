#!/usr/bin/env bash
# Usage: bash ops/run_reduced_dynamic.sh val /absolute/fresh-output --suite schedule
set -euo pipefail
code=$(cd "$(dirname "$0")/.." && pwd)
data=${FTIC_DATA:-/FLIC/distill-z1}
export CE_L_CKPT=${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}
export PYTHONPATH="$code/src:${PYTHONPATH:-}"
split=${1:?Specify val, hold or test}
out=$(realpath -m "${2:?Specify a fresh output directory}")
shift 2
cd "$data"
if [[ ! -e "$code/inputs" ]]; then
  ln -s "$data/inputs" "$code/inputs"
fi
for file in "$CE_L_CKPT" "$code/inputs/test.txt" large/split.json "$code/inputs/raw.zip" "$code/inputs/prediction.z"; do
  [[ -r "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
python3 "$code/ops/eval_reduced_dynamic.py" --config "${FTIC_CONFIG:-$code/compact.json}" --split "$split" --out "$out" "$@"
