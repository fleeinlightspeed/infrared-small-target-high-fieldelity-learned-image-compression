#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/necessary_proxy.py" --model gain --scheme "$1"
python3 -u "$N/code/evaluate.py" --predictor "$O/fit/final.pt"
