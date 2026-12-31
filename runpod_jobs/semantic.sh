#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=/workspace/acl-runpod
py="$base/.venv/bin/python"
export HF_HOME="$base/.hf" HF_HUB_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
trap 'echo "Semantic job exited. The pod continues billing until stopped."' EXIT
for file in acl-results.tar.gz extra-results.tar.gz; do
  test -s "$base/$file" || { echo "Wait for the earlier jobs to finish"; exit 1; }
done
"$py" - <<'PY'
import torch
from src.acl_validation.semantic import load
if torch.cuda.device_count() < 2:
    raise ValueError("Expected two visible GPUs")
print("Verified", len(load()), "prompts per checkpoint")
PY
mkdir semantic.started || { echo "Already launched in this folder. Check logs."; exit 1; }
CUDA_VISIBLE_DEVICES=0 timeout -k 15 1800 "$py" -m src.acl_validation.semantic 300M & a=$!
CUDA_VISIBLE_DEVICES=1 timeout -k 15 1800 "$py" -m src.acl_validation.semantic 1B & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if (( status )); then echo "Worker failed, check logs."; exit 1; fi
"$py" -m src.acl_validation.semantic summarize
"$py" -m pip freeze > environment.txt
tar czf semantic-results.tar.gz semantic.json scores_{300M,1B}_{code,no_code}.npy environment.txt inputs.jsonl.gz src/acl_validation/semantic.py
echo "Download semantic-results.tar.gz"
