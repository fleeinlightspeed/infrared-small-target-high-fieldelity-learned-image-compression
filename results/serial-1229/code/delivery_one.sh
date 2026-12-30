#!/usr/bin/env bash
# Independent file check for a single frozen method. No project PYTHONPATH fallback.
set -euo pipefail
(cd "$N/encoder" && sha256sum --check --quiet SHA256SUMS)
export PYTHONPATH="$PWD/$N/encoder/src:$PWD/deps"
python3 -P -u "$N/code/deploy_check.py" "$1"

