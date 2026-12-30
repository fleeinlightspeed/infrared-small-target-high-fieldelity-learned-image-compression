#!/usr/bin/env bash
# Use isolated copies of the 26 December environment. Write nowhere under the old run.
set -euo pipefail
old=/FLIC/ce-thu-hit-1226/validated
dest="$PWD/$N/side"
log="$PWD/$O"
tool="$PWD/$N/code"
deps="$PWD/deps"
mkdir -p "$dest"/{scratch,runs}/extraA
if [[ ! -d "$dest/src" ]]; then
  cp -R "$old/src" "$dest/src"
  for d in inputs lib cache runs/extraA/train scratch/extraA/train runs/originalA; do
    ln -s "$old/$d" "$dest/$d"
  done
fi
export CE_STRICT=1 CE_A_CKPT=/FLIC/FTIC-A-Q/experiments/sft_acdef/A/epoch_100.pt
export CE_GRAPH=0 CE_GPU_MIB=1750 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CE_THREADS=2 OMP_WAIT_POLICY=PASSIVE PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$dest/src:$deps"
cd "$dest"
sha256sum src/{block_stream,fold_stream,anchor_stream,price_side,base,score,train_block,train_fold,residual_train,residual_data,residual_net,pack,joint,paired_budget,direct_a,plain_edit}.py > "$log/source.sha256"
case "$1" in
  cnn)
    export CE_GPU_MIB=1640
    test ! -d runs/extraA/filter
    python -u src/residual_train.py
    files="filter/epoch_100.pt filter/inputs.json filter/settings.json filter/model.json filter/history.json"
    ;;
  block|fold)
    python -u "src/train_$1.py"
    files="${1}_fit/fit.json"
    ;;
  rate)
    python -u src/price_side.py --calibrate
    files="calibration/fit.json"
    ;;
  extract)
    # Recovery of a fully written solver run. Never repeat the solver here.
    tag=$2
    test "$(find "runs/$tag/packets" -name '*_z+0.json' | wc -l)" = "$3"
    python -P -u "$tool/older_real.py" "$tag" "$3" "$old" "$log"
    exit 0
    ;;
  alternative)
    tag=$2
    n=32
    case "$tag" in
      Aone_Sharp|Aone_Feed|Aone_Unit)
        n=664;;
      A5_gao)
        n=664
        python -u src/direct_a.py gao --steps 5 --start 0 --n "$n";;
      TPair16|TControl18|TLongZ)
        python -u src/joint.py --prefix T --n 32 --split test --methods "${tag:1}";;
      TPair32)
        python -u src/paired_budget.py --prefix T --n 32 --split test --methods Pair32;;
      *) exit 33;;
    esac
    python -P -u "$tool/older_real.py" "$tag" "$n" "$old" "$log"
    exit 0
    ;;
  run)
    python -P -u "$tool/side_replay.py" "$2" "$log"
    exit 0
    ;;
  *) exit 23;;
esac
for f in $files; do
  cp "runs/extraA/$f" "$log/"
  sha256sum "runs/extraA/$f" "$old/runs/extraA/$f" >> "$log/hashes.sha256"
  if [ "$f" != filter/history.json ]; then
    cmp "runs/extraA/$f" "$old/runs/extraA/$f"
    echo "$f identical"
  fi
done
