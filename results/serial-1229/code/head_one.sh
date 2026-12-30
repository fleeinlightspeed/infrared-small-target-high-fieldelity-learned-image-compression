#!/usr/bin/env bash
set -euo pipefail
python3 -u "$N/code/remove_head.py" "$1" "$2"
python3 -u "$N/code/evaluate.py" --weights "$O/ablated.pt"

