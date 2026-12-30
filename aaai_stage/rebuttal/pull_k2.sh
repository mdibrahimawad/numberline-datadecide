#!/usr/bin/env bash
# rb-k2 has no TCP port, only RunPod's SSH proxy (no scp/rsync): every 5 min, stream its
# /workspace/out as base64 through the terminal into results_rebuttal/k2/, then copy new comparison
# results to rb-paper so paper's runner skips the jobs the k2 GPUs already did.
cd "$(dirname "$0")/.."
PROXY=9iljxkm25zqgw9-6441213e@ssh.runpod.io; PAPER=213.181.105.225; PAPER_PORT=16774
mkdir -p results_rebuttal/k2
while true; do
  tmp=$(mktemp)
  printf 'stty -echo; echo; echo B64_BEGIN; tar czf - -C /workspace/out . | base64 -w 76; echo B64_END; exit\n' \
    | timeout 300 ssh -tt -o BatchMode=yes -o ConnectTimeout=20 "$PROXY" 2>/dev/null | tr -d '\r' \
    | sed -n '/^B64_BEGIN$/,/^B64_END$/p' | sed '1d;$d' > "$tmp"
  if [ -s "$tmp" ] && base64 -D -i "$tmp" | tar xzf - -C results_rebuttal/k2 2>/dev/null; then
    n=$(ls results_rebuttal/k2/comparison 2>/dev/null | wc -l | tr -d ' ')
    rsync -az --ignore-existing -e "ssh -o BatchMode=yes -o ConnectTimeout=15 -p $PAPER_PORT" \
      results_rebuttal/k2/comparison/ "root@$PAPER:/workspace/out/comparison/" 2>/dev/null \
      && echo "$(date -u +%FT%TZ) pulled k2 ($n comparison results), synced to paper" \
      || echo "$(date -u +%FT%TZ) pulled k2 ($n comparison results), sync to paper FAILED"
  else
    echo "$(date -u +%FT%TZ) pull k2 FAILED"
  fi >> results_rebuttal/pull.log
  rm -f "$tmp"; sleep 300
done
