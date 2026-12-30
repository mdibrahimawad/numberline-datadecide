#!/usr/bin/env bash
# Laptop side: pull every pod's /workspace/out (results + all logs) into results_rebuttal/<shard>/
# every 10 minutes, so everything is kept for later investigation even if a pod disappears.
# Usage: bash rebuttal/pull_loop.sh shard=ip:port [shard=ip:port ...]
cd "$(dirname "$0")/.."
while true; do
  for spec in "$@"; do
    S=${spec%%=*}; T=${spec#*=}; mkdir -p "results_rebuttal/$S"
    if rsync -az --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -p ${T##*:}" \
        "root@${T%%:*}:/workspace/out/" "results_rebuttal/$S/"; then
      echo "$(date -u +%FT%TZ) pulled $S ($(du -sh "results_rebuttal/$S" | cut -f1))"
    else
      echo "$(date -u +%FT%TZ) pull FAILED $S"
    fi
  done >> results_rebuttal/pull.log
  sleep 600
done
