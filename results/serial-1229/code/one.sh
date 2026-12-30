#!/usr/bin/env bash
# One invocation handles a single comparison arm. No launcher queue.
set -euo pipefail
source serial-1229/code/env.sh
id=$1
shift
[[ "$id" =~ ^[A-Za-z0-9_]+$ ]]
# The restarted instance's network mount retained flock after process exit.
# Use the host kernel for flock and atomic mkdir on shared storage.
host_lock="/tmp/ftic-serial-1229-${UID}.lockdir"
mkdir -p -m 700 "$host_lock"
[[ ! -L "$host_lock" && -O "$host_lock" ]]
exec 9>"$host_lock/active.lock"
flock -n 9
mkdir "$N/active-run"
trap 'rmdir -- "$N/active-run"' EXIT
export O=$N/runs/$id
mkdir "$O"
date -u +%FT%TZ > "$O/start"
printf '%q ' "$@" > "$O/command"
status=0
"$@" > "$O/run.log" 2>&1 || status=$?
date -u +%FT%TZ > "$O/end"
echo "$status" > "$O/status"
tail -n 12 "$O/run.log"
exit "$status"
