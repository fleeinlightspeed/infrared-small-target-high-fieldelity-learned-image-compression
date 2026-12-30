# Source in the original private FTIC experiment root.
set -euo pipefail
umask 077
export N=serial-1229
export C=r4-block-grpo-1228/code
export PATH="/root/ce-venv-1226/bin:/opt/conda/bin:$PATH"
export CE_L_CKPT="/FLIC/FTIC-A-Q/experiments/drop_lm/L/epoch_100.pt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/$N/code:$PWD/$C/src:$PWD/$C/ops:$PWD/deps"
export PYTHONHASHSEED=1729
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$N/runs"

