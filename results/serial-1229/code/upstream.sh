#!/usr/bin/env bash
set -eu
kind=$1
v=dynamic-1227/v34
cfg=$C/compact.json
out=$O/fit
case $kind in
world)
  ref=overnight-1227/world_conv
  export PYTHONPATH="$PWD/$v/src:$PWD/$v/ops:$PYTHONPATH"
  trainer=$v/ops/train_template.py
  python3 -u "$trainer" --bank overnight-1227/convbank --impulses overnight-1227/convbank/impulses16.pt --test inputs/test.txt --out "$out"
  ;;
spatial)
  ref=dynamic-1227/spatial
  export PYTHONPATH="$PWD/$v/src:$PWD/$v/ops:$PYTHONPATH"
  trainer=$v/ops/train_spatial.py
  python3 -u "$trainer" --start "$N/runs/J01/fit/world.pt" --out "$out"
  ;;
latent|gain|split|delta)
  ref=reduced-1228tex/$kind
  opts=()
  if [[ $kind = gain || $kind = split ]]; then
    opts=(--initial "$N/runs/J03/fit/proxy.pt")
  fi
  trainer=$C/ops/fit_reduced_$kind.py
  python3 -u "$trainer" --config "$cfg" --out "$out" "${opts[@]}"
  ;;
*) exit 2 ;;
esac
sha256sum "$trainer" > "$O/trainer.sha256"
python3 "$N/code/upstream_check.py" "$kind" "$out" "$ref"
if [[ -f "$out/estimates.pt" ]]; then
  mkdir -p "$N/observations"
  mv "$out/estimates.pt" "$N/observations/$kind.pt"
fi
