#!/usr/bin/env bash
# Fit a single branch on the existing, signed training data and evaluate that branch.
set -euo pipefail
mode=$1
src=z-split-1228
shared="$N/ztrain"
case "$mode" in
    control)
        mkdir "$shared"
        cp "$src"/{PROTOCOL.md,hard.pt,values_sha.json,z_*.py,z_split_run.sh,check.status,swap.status} "$shared"
        cp -R "$src/check" "$shared/check"
        ;;
    joint)
        test -f "$shared/control/manifest.json"
        ;;
    *) exit 2 ;;
esac
bash "$shared/z_split_run.sh" "$mode"
cp -R "$shared/$mode" "$O/fit"
cp "$shared/$mode.log" "$O/fit/fit.log"
pred="$O/fit/split.pt"
if [[ "$mode" == control ]]; then
    pred="reduced-1228tex/split/proxy.pt"
fi
python3 -u "$N/code/z_rollout.py" --predictor "$pred" --weights "$O/fit/actor.pt"

