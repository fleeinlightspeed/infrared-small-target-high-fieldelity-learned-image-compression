#!/usr/bin/env bash
# Run in a dedicated directory with private FTIC data and the existing Z cache.
set -euo pipefail
umask 077
dest=$(cd "$(dirname "$0")" && pwd)
root="${FTIC_DATA:-/FLIC/distill-z1}"
code="${FTIC_CODE:-$root/r4-block-grpo-1228/code}"
export PATH="/root/ce-venv-1226/bin:/opt/conda/bin:$PATH"
export CE_L_CKPT="${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}"
export PYTHONPATH="$dest:$root/z-residual-1228:$root/z-pilot-1228:$code/src:$root/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$root"
exec 9>"$dest/lock"
flock -n 9
case "$1" in
  swap|evaluate) entry=z_split_stream.py ;;
  check|control|joint) entry=z_split_train.py ;;
  *) exit 2 ;;
esac
test ! -f "$dest/$1/manifest.json"
status=0
python3 -u "$dest/$entry" "$1" --dest "$dest" --config "$code/compact.json" > "$dest/$1.log" 2>&1 || status=$?
echo "$status" > "$dest/$1.status"
tail -n 18 "$dest/$1.log"
exit "$status"
