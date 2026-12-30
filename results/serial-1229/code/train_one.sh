#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/fit.py" "$@"
python3 -u "$N/code/evaluate.py" --weights "$O/fit/final.pt"

