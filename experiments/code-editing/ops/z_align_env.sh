#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH="/root/ce-venv-1226/bin:/opt/conda/bin:$PATH"
export FTIC_DATA="${FTIC_DATA:-/FLIC/distill-z1}"
export CE_L_CKPT="${CE_L_CKPT:-/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt}"
export PILOT="$FTIC_DATA/z-pilot-1228"
export ALIGN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$PILOT:$FTIC_DATA/r4-block-grpo-1228/code/src:$FTIC_DATA/deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$FTIC_DATA"
