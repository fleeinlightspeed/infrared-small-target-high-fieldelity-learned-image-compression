#!/usr/bin/env bash
# Reproduce the limited CPU pilot from the authorized offline cache.
set -euo pipefail
umask 077
S=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
P=$(cd "$S/../.." && pwd)
PYTHON=${PYTHON:-python}
export PYTHONDONTWRITEBYTECODE=1
: "${OUT:?Directory for a new run}"
: "${ART:?Parent directory of the teacher overnight-1227 directory}"
: "${CACHE:?Directory containing bank, convbank and impulse}"
: "${ARCHIVE:?Path to published.zip}"
: "${SPLIT:?Path to the fixed large/split.json}"
REFS=${REFS:-"$P/refs"}
if [[ ! -e "$REFS/frozen.json" ]]; then REFS="$P/../../results/overnight-1227"; fi
REFERENCE="$REFS/details.csv"
if [[ ! -e "$REFERENCE" ]]; then REFERENCE="$REFS/check-refresh/details.csv"; fi
mkdir "$OUT"
TRAIN="$OUT/first_control"
DATA="$OUT/soft_data"
"$PYTHON" "$S/replay_first.py" --artifacts "$ART" --cache "$CACHE" --archive "$ARCHIVE" \
    --split "$SPLIT" --config "$REFS/frozen.json" --reference "$REFERENCE" --out "$DATA"
"$PYTHON" "$S/train_bc.py" --cache "$DATA" --visual-control --split "$SPLIT" \
    --out "$TRAIN" --batch 20 --threads 3 --epochs 16
"$PYTHON" "$S/imitate_check.py" --cache "$DATA" --run "$TRAIN" --split "$SPLIT" \
    --group hold --out "$OUT/first_eval.json"
"$PYTHON" "$S/direction_check.py" --cache "$DATA" --out "$OUT/direction.json"
"$PYTHON" "$S/symbol_probe.py" --data "$DATA" --run "$TRAIN" --bank "$CACHE" \
    --out "$OUT/symbol_compare" --split "$SPLIT"
"$PYTHON" "$S/check_controls.py" --data "$DATA" --run "$TRAIN" --bank "$CACHE" \
    --symbol "$OUT/symbol_compare/results.json" --split "$SPLIT" \
    --imitation "$OUT/first_eval.json" --out "$OUT/matched.json"
"$PYTHON" "$S/replay_one.py" --data "$DATA" --bank "$CACHE" \
    --student "$OUT/symbol_compare/student_first8.pt" --paths "$ART/overnight-1227/path_G32/path.csv" \
    --split "$SPLIT" --run "$TRAIN" --out "$OUT/measured_first"
"$PYTHON" "$S/soft_compare.py" --data "$DATA" --bank "$CACHE" --split "$SPLIT" \
    --run "$TRAIN" --out "$OUT/heads"
"$PYTHON" "$S/summarize_one.py" --single "$OUT/measured_first" --heads "$OUT/heads" \
    --bank "$CACHE" --out "$OUT/boot.json"
