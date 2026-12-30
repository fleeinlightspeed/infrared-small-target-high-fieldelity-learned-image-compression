#!/usr/bin/env bash
# Launch from a new directory in the existing private data environment.
set -euo pipefail
umask 077
dest=$(cd "$(dirname "$0")" && pwd)
root="${FTIC_DATA:-/FLIC/distill-z1}"
code="${FTIC_CODE:-$root/r4-block-grpo-1228/code}"
pilot="$root/z-pilot-1228"
export PATH="/root/ce-venv-1226/bin:/opt/conda/bin:$PATH"
export CE_L_CKPT="${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}"
export PYTHONPATH="$pilot:$code/src:$root/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$root"
exec 9>"$dest/lock"
flock -n 9
args=(--pilot "$pilot/result" --config "$code/compact.json" --dest "$dest")
case "$1" in
    check) args+=(--check) ;;
    collect) test "$(cat "$dest/check.status")" = 0 ;;
    *) exit 2 ;;
esac
test ! -e "$dest/observations/plan.json"
status=0
python3 -u "$dest/z_residual_collect.py" "${args[@]}" > "$dest/$1.log" 2>&1 || status=$?
echo "$status" > "$dest/$1.status"
cat "$dest/$1.log"
exit "$status"
