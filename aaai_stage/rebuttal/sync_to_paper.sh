#!/usr/bin/env bash
# Copy comparison results that helper pods produced for paper's jobs onto rb-paper (every 5 min), so
# paper's runner skips them. Usage: bash rebuttal/sync_to_paper.sh ip:port [ip:port ...]
cd "$(dirname "$0")/.."
while true; do
  for t in "$@"; do
    d=$(mktemp -d)
    rsync -az --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -p ${t##*:}" "root@${t%%:*}:/workspace/out/comparison/" "$d/" 2>/dev/null \
      && rsync -az --ignore-existing -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -p 16774" "$d/" root@213.181.105.225:/workspace/out/comparison/ 2>/dev/null \
      && echo "$(date -u +%FT%TZ) synced $(ls "$d" | wc -l | tr -d ' ') comparison results from $t to paper" \
      || echo "$(date -u +%FT%TZ) sync from $t to paper FAILED"
    rm -rf "$d"
  done >> results_rebuttal/pull.log
  sleep 300
done
