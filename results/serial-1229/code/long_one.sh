#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/long_fit.py" --objective linear --epochs 46 --seed 1729
cmp "$N/runs/U08/fit/epoch_014.pt" "$O/fit/epoch_014.pt"
python3 -u "$N/code/evaluate.py" --weights "$O/fit/final.pt"
