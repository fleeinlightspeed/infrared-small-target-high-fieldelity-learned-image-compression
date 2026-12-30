#!/usr/bin/env bash
set -euo pipefail
dest="$N/clean_cache"
test ! -e "$dest"
python3 -u "$N/code/collect_dynamic.py" --out "$dest" --count 583 --direct 128 --saving 16 --chunk 16
cp "$dest/config.json" "$dest/hashes.json" "$O/"
python3 -u "$N/code/cache_audit.py" dynamic-1227/wide "$dest" "$O/audit.json"

