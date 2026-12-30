#!/usr/bin/env bash
set -euo pipefail
export CE_STRICT=0 CE_THREADS=2
export WORK=$PWD/roi-markov-1227/g32-v1
export RP=$WORK/code/prototypes
First=roi-distill-1227/full01
Joint=roi-joint-1227/g32-v1
action=$1
shift
export PYTHONPATH="$RP/roi_markov:$RP/roi_joint:$RP/roi_policy_v1:$PYTHONPATH"
case "$action" in
    bc)
        python3 -u "$First/code/prototypes/roi_policy_v1/train_bc.py" --cache "$First/run/encoded" --out "$O/fit" --seed 1729 --epochs 32 --batch 24 --lr .002
        args=(--weights "$O/fit/chosen.pt" --first --steps 32)
        ;;
    joint)
        temp=$1
        shift
        python3 -u "$Joint/code/prototypes/roi_joint/train.py" --cache "$Joint/encoded" --soft "$Joint/soft" --out "$O/fit" --epochs 32 --temps "$temp" --seed 1729 --batch 24 --share 4 --lr .002 "$@"
        args=(--weights "$O/fit/T$temp/chosen.pt" --steps 32)
        ;;
    eval)
        args=("$@")
        ;;
    *) exit 2 ;;
esac
python3 -u "$N/code/roi_eval.py" "${args[@]}"

