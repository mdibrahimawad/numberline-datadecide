#!/usr/bin/env bash
# Laptop-side driver for one shard per pod (see rebuttal/jobs.py and rebuttal/pod.py).
#   bash rebuttal/launch.sh up <shard>      create the pod (budget-checked, self-deleting), copy code + HF
#                                           token, set up the environments, start the shard in tmux
#   bash rebuttal/launch.sh watch <shard>   pull results every 10 min; when the shard writes DONE,
#                                           pull once more and delete the pod
#   bash rebuttal/launch.sh pull <shard>    one pull now
#   TARGET=<ip>:<port> bash rebuttal/launch.sh attach <shard>
#                                           for a pod created by hand in the console (no API key on
#                                           this laptop): start the on-pod deadline watchdog over SSH,
#                                           then the same setup as `up`; watch/pull also honour TARGET
set -euo pipefail
cd "$(dirname "$0")/.."
ACTION="${1:?up|attach|watch|pull}"; SHARD="${2:?shard}"; NAME="rb-$SHARD"
PY=.venv/bin/python
RESULTS="results_rebuttal/$SHARD"

shard_field() { $PY -c "from rebuttal.jobs import SHARDS; v=SHARDS['$SHARD']['$1']; print(','.join(v) if isinstance(v, list) else v)"; }
target() {
  if [ -n "${TARGET:-}" ]; then echo "${TARGET##*:} ${TARGET%%:*}"
  else $PY -m rebuttal.pod ssh "$NAME" | sed -E 's/.* -p ([0-9]+) root@(.*)/\1 \2/'; fi
}
SSHOPT=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=20 -i "$HOME/.ssh/id_ed25519")
remote() { read -r PORT IP < <(target); ssh "${SSHOPT[@]}" -p "$PORT" "root@$IP" "$@"; }

# Runs on the pod. The pod's own RUNPOD_API_KEY / RUNPOD_POD_ID are in PID 1's environment
# (SSH sessions do not inherit them); this key can delete only this pod.
REMOVE_POD='while IFS= read -r -d "" kv; do
  case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*) export "$kv" ;; esac
done < /proc/1/environ
curl -sf -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" \
  || runpodctl remove pod "$RUNPOD_POD_ID"'

delete_pod() {
  if [ -n "${TARGET:-}" ]; then remote bash -s <<< "$REMOVE_POD"; else $PY -m rebuttal.pod delete "$NAME"; fi
}

setup_and_start() {
  read -r PORT IP < <(target)
  for _ in $(seq 30); do ssh "${SSHOPT[@]}" -p "$PORT" "root@$IP" true 2>/dev/null && break; sleep 10; done
  ssh "${SSHOPT[@]}" -p "$PORT" "root@$IP" "mkdir -p /workspace/nl /workspace/hf_cache /workspace/out"
  rsync -az -e "ssh ${SSHOPT[*]} -p $PORT" --exclude __pycache__ src utils rebuttal requirements.txt \
    "root@$IP:/workspace/nl/"
  # HF token for gated/rate-limited downloads; copied over SSH, never put in the pod's env config
  [ -f "$HOME/.cache/huggingface/token" ] && \
    scp -q "${SSHOPT[@]}" -P "$PORT" "$HOME/.cache/huggingface/token" "root@$IP:/workspace/hf_cache/token"
  ssh "${SSHOPT[@]}" -p "$PORT" "root@$IP" "bash /workspace/nl/rebuttal/setup_pod.sh $(shard_field envs) 2>&1 | tail -20"
  ssh "${SSHOPT[@]}" -p "$PORT" "root@$IP" \
    "cd /workspace/nl && tmux new -d -s jobs 'HF_HOME=/workspace/hf_cache python3 -m rebuttal.jobs run $SHARD 2>&1 | tee /workspace/out/runner_$SHARD.log'"
  echo "[launch] $SHARD running on $NAME ($IP:$PORT)"
}

pull() {
  read -r PORT IP < <(target)
  mkdir -p "$RESULTS"
  rsync -az -e "ssh ${SSHOPT[*]} -p $PORT" "root@$IP:/workspace/out/" "$RESULTS/"
}

case "$ACTION" in
  up)
    $PY -m rebuttal.pod create --name "$NAME" --gpus "$(shard_field gpus)" --hours "$(shard_field hours)"
    for _ in $(seq 60); do target >/dev/null 2>&1 && break; sleep 10; done
    setup_and_start
    ;;
  attach)
    : "${TARGET:?set TARGET=<ip>:<port> (public IP and SSH port shown in the console)}"
    SECS=$(( $(shard_field hours) * 3600 ))
    # deadline watchdog, started once per pod and detached from the SSH session
    printf 'sleep %s\n%s\n' "$SECS" "$REMOVE_POD" | remote "mkdir -p /workspace && cat > /workspace/watchdog.sh.new"
    remote bash -s <<EOF
grep -q RUNPOD_POD_ID= /proc/1/environ || { echo "[attach] no RUNPOD_POD_ID on this machine"; exit 1; }
if [ ! -f /workspace/DEADLINE_EPOCH ]; then
  echo \$(( \$(date +%s) + $SECS )) > /workspace/DEADLINE_EPOCH
  mv /workspace/watchdog.sh.new /workspace/watchdog.sh
  nohup setsid bash /workspace/watchdog.sh > /workspace/watchdog.log 2>&1 < /dev/null &
fi
echo "[attach] pod self-deletes at \$(date -d @\$(cat /workspace/DEADLINE_EPOCH))"
EOF
    setup_and_start
    ;;
  pull) pull ;;
  watch)
    while true; do
      if pull 2>/dev/null; then
        echo "[watch] $(date +%H:%M) $SHARD: $(cat "$RESULTS/PROGRESS_$SHARD" 2>/dev/null || echo starting)"
        if [ -f "$RESULTS/DONE" ]; then
          pull && delete_pod
          echo "[watch] $SHARD done; failed jobs: $(grep -c . "$RESULTS/FAILED" || true)"; exit 0
        fi
      else
        echo "[watch] $(date +%H:%M) $SHARD: pod unreachable (deleted at its deadline?)"
        [ -n "${TARGET:-}" ] && exit 1
        $PY -m rebuttal.pod status | grep "$NAME" || true
        $PY -m rebuttal.pod status | grep -q "$NAME.*ended" && exit 1
      fi
      sleep 600
    done
    ;;
esac
