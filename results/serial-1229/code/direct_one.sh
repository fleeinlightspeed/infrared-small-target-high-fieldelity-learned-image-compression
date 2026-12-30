#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/train_direct.py" --bank "$N/clean_cache" --out "$O/fit" --updates 3374 --seed 1729
cmp "$O/fit/final.pt" "$N/runs/M07/fit/final.pt"
python3 -u "$N/code/evaluate.py" --weights "$O/fit/final.pt"
