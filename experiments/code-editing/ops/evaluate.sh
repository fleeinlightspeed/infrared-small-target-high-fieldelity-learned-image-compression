#!/usr/bin/env bash
# Usage: bash ops/evaluate.sh OUTDIR [TAG ...] ; TRAJECTORIES and LIMIT optional.
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1
shift
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 CE_THREADS=${CE_THREADS:-2}
${RUNPY:-python} src/review.py "$name" "$@" --limit "${LIMIT:-0}" --trace "${TRAJECTORIES:-0}"
python ops/analyze.py "$name" "$@"
python ops/packets.py "$name" "$@"
