#!/usr/bin/env bash
# Only after all 16 measurement files and replay checks are complete.
set -euo pipefail
source "$(dirname "$0")/z_align_env.sh"
test "$(cat "$ALIGN/collect.status")" = 0
test ! -e "$ALIGN/fit"
python3 -u "$ALIGN/z_align_eval.py" "$PILOT/result" "$ALIGN/values" "$ALIGN/fit"
python3 -u "$ALIGN/z_align_eval.py" "$PILOT/result" "$ALIGN/values" "$ALIGN/replay" --replay "$ALIGN/fit" > "$ALIGN/replay.log"
for f in states.csv hold.csv summary.json fit.json values_sha.json; do
    cmp "$ALIGN/fit/$f" "$ALIGN/replay/$f"
done
echo 'PASS one aligned fit and five exact frozen replay checks'
