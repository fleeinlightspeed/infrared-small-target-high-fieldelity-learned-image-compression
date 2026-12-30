#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/proxy_fit.py" "$@"
python3 -u "$N/code/evaluate.py" --predictor "$O/fit/final.pt"

