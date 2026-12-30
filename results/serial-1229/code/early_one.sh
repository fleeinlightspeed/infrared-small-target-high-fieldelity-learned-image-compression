#!/usr/bin/env bash
set -euo pipefail
kind=$1
steps=$2
shift 2
python3 -u "$N/code/early_fit.py" "$@"
python3 -u "$N/code/standalone.py" --kind "$kind" --steps "$steps" --weights "$O/fit/final.pt"

