#!/usr/bin/env bash
# A single arm shares the exact schedule prefix with the long original.
set -euo pipefail
arm=$1
epochs=$2
python3 -u "$C/ops/train_block_grpo.py" --config "$C/compact.json" --run "$arm" --arm "$arm" --seed 122809 --group 8 --batch 8 --lr 1e-5 --epochs "$epochs" --out "$O/fit"
ck=$(printf 'actor-%02d.pt' "$epochs")
python3 -u "$N/code/evaluate.py" --weights "$O/fit/$ck"

