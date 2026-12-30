#!/usr/bin/env bash
set -euo pipefail
export BASE=$PWD/roi-markov-1227/g32-v1
export PRIOR=$PWD/roi-dagger30-1228/run1
export OLD_RANDOM=$PWD/roi-random-grpo-1228/primary
export WORK=$PWD/$N/random_replay/$(basename "$O")
export RP=$OLD_RANDOM/code/prototypes
export CE_STRICT=0 CE_THREADS=2 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$RP/roi_overnight:$RP/roi_markov:$RP/roi_joint:$RP/roi_policy_v1:$PYTHONPATH"
python3 -u "$N/code/roi_random.py" "$@"
python3 -u "$N/code/roi_eval.py" --weights "$O/chosen.pt" --steps 32

