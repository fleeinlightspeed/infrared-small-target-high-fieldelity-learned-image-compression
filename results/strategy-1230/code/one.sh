#!/usr/bin/env bash
# Exactly one foreground process per invocation, no queued jobs.
set -euo pipefail
source serial-1229/code/env.sh
export D=strategy-1230
export PYTHONPATH="$PWD/$D/code:$PYTHONPATH"
id=$1
shift
[[ "$id" =~ ^[A-Za-z0-9_-]+$ ]]
exec 9>/tmp/ftic-strategy-1230.lock
flock -n 9
export O="$D/runs/$id"
mkdir "$O"
date -u +%FT%TZ > "$O/start"
echo $$ > "$O/pid"
printf '%q ' "$@" > "$O/command"
exitcode=0
"$@" > "$O/run.log" 2>&1 || exitcode=$?
date -u +%FT%TZ > "$O/end"
echo "$exitcode" > "$O/status"
exit "$exitcode"
