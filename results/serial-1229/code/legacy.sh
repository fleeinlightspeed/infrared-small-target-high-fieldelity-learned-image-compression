#!/usr/bin/env bash
# One training job, one frozen endpoint and one evaluation.
set -euo pipefail
model=$1
endpoint=$2
shift 2
if [[ $model == teacher ]]; then
    python3 -u "$N/code/train_response.py" --bank overnight-1227/bank --test inputs/test.txt --direct 16 32 64 64 --batch 12 --out "$O/fit" "$@"
elif [[ $model == dynamic ]]; then
    python3 -u "$N/code/train_dynamic.py" --bank dynamic-1227/wide --out "$O/fit" "$@"
else
    exit 2
fi
python3 -u "$N/code/evaluate.py" --actor "$model" --weights "$O/fit/$endpoint.pt"

