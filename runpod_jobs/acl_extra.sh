#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1 HF_HUB_ENABLE_HF_TRANSFER=0
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
test -s acl-results.tar.gz || { echo "Finish and download the main results first"; exit 1; }
.venv/bin/python - <<'PY'
import json,torch
from pathlib import Path
from src.acl_validation.acquire import gate
from src.acl_validation.parsing import REVISIONS
if torch.cuda.device_count()<2: raise ValueError("Expected two GPUs")
folder=Path("frozen")
digest=json.loads((folder/"manifest.json").read_text())["inputs_sha256"]
if gate(folder,REVISIONS,"full",32,digest,30,4): raise ValueError("Incomplete full run")
PY
worker() {
  if [[ ! -s review_controls/public_$2.json ]]; then
    CUDA_VISIBLE_DEVICES="$1" timeout 1800 .venv/bin/python -m runpod_jobs.acl_controls public "$2"
  fi
}
worker 0 300M & a=$!
worker 1 1B & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
if (( status )); then echo "Check error before retry. Pod still billing."; exit 1; fi
.venv/bin/python - <<'PY'
import json,numpy as np
from pathlib import Path
root=Path("review_controls")
for size in ("300M","1B"):
    report=json.loads((root/f"public_{size}.json").read_text())
    if report["digest"]!=json.loads((root/"control.json").read_text())["digest"]: raise ValueError("digest")
    with np.load(root/f"public_{size}.npz",allow_pickle=False) as scores:
        for a in ("no_code","code"):
            for seed in range(9201,9206):
                v=scores[f"{a}_{seed}"]
                if v.shape!=(7,3192) or not np.isfinite(v).all(): raise ValueError("Invalid scores")
PY
tar czf extra-results.tar.gz review_controls/control.json review_controls/public_*.json review_controls/public_*.npz
echo "Download extra-results.tar.gz. The pod is still billing."
