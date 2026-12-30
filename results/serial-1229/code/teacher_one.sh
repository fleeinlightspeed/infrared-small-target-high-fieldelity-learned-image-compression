#!/usr/bin/env bash
set -euo pipefail
endpoint=$1
shift
python3 -u "$N/code/matched_teacher.py" --bank overnight-1227/bank --test inputs/test.txt --direct 16 32 64 64 --batch 12 --out "$O/fit" "$@"
python3 -u "$N/code/evaluate.py" --actor teacher --weights "$O/fit/$endpoint.pt"

