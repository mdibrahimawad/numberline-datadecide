#!/usr/bin/env bash
# Copy comparison results that helper pods produced onto a target pod (every 5 min), so
# paper's runner skips them. Usage: TARGET=ip:port bash rebuttal/sync_to_paper.sh ip:port [ip:port ...] (default target rb-paper)
cd "$(dirname "$0")/.."
TARGET=${TARGET:-213.181.105.225:16774}
while true; do
  for t in "$@"; do
    d=$(mktemp -d)
    rsync -az --timeout=60 -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -p ${t##*:}" "root@${t%%:*}:/workspace/out/comparison/" "$d/" 2>/dev/null \
      && rsync -az --ignore-existing -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -p ${TARGET##*:}" "$d/" root@${TARGET%%:*}:/workspace/out/comparison/ 2>/dev/null \
      && echo "$(date -u +%FT%TZ) synced $(ls "$d" | wc -l | tr -d ' ') comparison results from $t to $TARGET" \
      || echo "$(date -u +%FT%TZ) sync from $t to $TARGET FAILED"
    rm -rf "$d"
  done >> results_rebuttal/pull.log
  sleep 300
done
