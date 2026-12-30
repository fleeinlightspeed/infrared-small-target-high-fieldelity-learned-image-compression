#!/usr/bin/env bash
# Refit one action round on that round's original fixed G32 labels and initial actor.
set -euo pipefail
export BASE=$PWD/roi-markov-1227/g32-v1
export WORK=$PWD/roi-dagger30-1228/run1
export RP=$WORK/code/prototypes
S=$RP/roi_markov
export CE_STRICT=0 CE_THREADS=2
export PYTHONPATH="$S:$RP/roi_joint:$RP/roi_policy_v1:$PYTHONPATH"
i=$1
[[ "$i" =~ ^[1-6]$ ]]
raw=$WORK/R0$i
if [[ "$i" == 1 ]]; then
    init=$BASE/align2/chosen.pt
else
    init=$WORK/R0$((i-1))/action/chosen.pt
fi
epochs=12
if (( i>=4 )); then epochs=30; fi
epochs=${2:-$epochs}
observed=()
for ((j=1;j<=i;j++)); do observed+=("$WORK/R0$j/visits"); done
python3 -u "$S/fit.py" --cache "$BASE/encoded" --soft "$BASE/soft" --out "$O/action" --kind aligned --width 24 --init "$init" --visited "${observed[@]}" --aggregate --seed "$((1729+i))" --epochs "$epochs" --lr .0012 --batch 24 --share 4 --temperature 2
endpoints=$raw/endpoints
if ! cmp -s "$raw/action/chosen.pt" "$O/action/chosen.pt"; then
    endpoints=$N/roi_ep_$(basename "$O")
    python3 -u "$S/collect_endpoints.py" --config "$WORK/code/refs/frozen.json" --cache "$BASE/encoded" --student "$O/action/chosen.pt" --out "$endpoints" --batch 8
fi
python3 -u "$S/fit_endpoints.py" --cache "$endpoints" --student "$O/action/chosen.pt" --out "$O/stop" --seed 1729 --epochs 60
sha256sum "$raw/action/chosen.pt" "$O/action/chosen.pt" "$raw/stop/chosen.pt" "$O/stop/chosen.pt" > "$O/lineage.sha256"
python3 -u "$N/code/roi_eval.py" --weights "$O/stop/chosen.pt" --steps 32

