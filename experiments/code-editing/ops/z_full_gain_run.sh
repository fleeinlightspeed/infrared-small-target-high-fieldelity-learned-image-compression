#!/usr/bin/env bash
# Copy this launcher, z_full_gain_collect.py and PROTOCOL.md to a new private run directory.
set -euo pipefail
umask 077
dest=$(cd "$(dirname "$0")" && pwd)
root="${FTIC_DATA:-/FLIC/distill-z1}"
code="${FTIC_CODE:-$root/r4-block-grpo-1228/code}"
export PATH="/root/ce-venv-1226/bin:/opt/conda/bin:$PATH"
export CE_L_CKPT="${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}"
export PYTHONPATH="$dest:$root/z-residual-1228:$root/z-pilot-1228:$code/src:$root/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$root"
exec 9>"$dest/lock"
flock -n 9
test ! -e "$dest/records/manifest.json"
status=0
python3 -u "$dest/z_full_gain_collect.py" --dest "$dest" --config "$code/compact.json" \
    --student "${FTIC_STUDENT:-$root/z-split-1228/hard.pt}" > "$dest/collect.log" 2>&1 || status=$?
echo "$status" > "$dest/collect.status"
tail -n 20 "$dest/collect.log"
exit "$status"
