#!/usr/bin/env bash
set -euo pipefail
case "$1" in
    2718) ref=U18 ;;
    3141) ref=U19 ;;
    *) exit 2 ;;
esac
python3 -u "$N/code/long_repeat.py" --objective linear --epochs 46 --seed "$1"
cmp "$N/runs/$ref/fit/epoch_014.pt" "$O/fit/epoch_014.pt"
python3 -u "$N/code/evaluate.py" --weights "$O/fit/final.pt"

