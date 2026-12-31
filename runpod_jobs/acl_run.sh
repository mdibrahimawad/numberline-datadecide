#!/usr/bin/env bash
# Dedicated Linux GPU. This never creates, stops or terminates a pod.
set -euo pipefail
cd "$(dirname "$0")/.."
stage="${1:-}"
case "$stage" in
  pilot|full) ;;
  *) echo "Usage: bash runpod_jobs/acl_run.sh pilot|full"; exit 2 ;;
esac
export HF_HOME="$PWD/.hf" OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1 HF_HUB_DOWNLOAD_TIMEOUT=180
test -s frozen/manifest.json && test -s frozen/inputs.jsonl.gz || { echo "Missing frozen inputs"; exit 1; }
if [[ "$stage" == pilot ]]; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  python3 -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python 3.10-3.12"'
  if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
  fi
  timeout 1800 .venv/bin/python -m pip install --no-cache-dir -r runpod_jobs/acl_requirements.txt
fi
.venv/bin/python -c 'import torch, hf_olmo, sklearn; assert torch.cuda.is_available(), "No GPU"; print(torch.cuda.get_device_name(0))'
# Reserve at a conservative upper rate of $2/hour. Use only at or below it.
.venv/bin/python -m runpod_jobs.acl_parsing "$stage" --hourly 2 --budget 30
if [[ "$stage" == pilot ]]; then
  echo "Pilot complete. Full run has NOT started. Send the timings for review."
else
  .venv/bin/python - <<'CHECK'
import hashlib, json, numpy as np
from pathlib import Path
for size in ("300M","1B"):
    report = json.loads(Path(f"frozen/full_{size}.json").read_text())
    scores = Path(f"frozen/scores_{size}.npz")
    if hashlib.sha256(scores.read_bytes()).hexdigest() != report["scores_sha256"]:
        raise ValueError("Score digest mismatch")
    with np.load(scores, allow_pickle=False) as data:
        if set(data.files) != {f"{a}_{s}" for a in ("code","no_code") for s in range(8101,8106)}:
            raise ValueError("Incomplete model pair")
        for key in data.files:
            x = data[key]
            if x.shape != (7,5400) or not np.isfinite(x).all():
                raise ValueError(key)
CHECK
  .venv/bin/python -m pip freeze > frozen/environment.txt
  tar czf acl-results.tar.gz frozen/manifest.json frozen/environment.txt frozen/pilot_*.json frozen/full_*.json frozen/scores_*.npz
  echo "Download acl-results.tar.gz and verify it before stopping the pod."
fi
echo "The pod continues billing until you stop it."
