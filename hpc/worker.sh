#!/usr/bin/env bash
set -euo pipefail
: "${TRIAL_DEADLINE:?Use run_sources.sh}"
: "${SLURM_JOB_ID:?No Slurm job}"
exec 9>source.lock
flock -n 9 || { echo "Another job holds this directory"; exit 1; }
[[ ! -e trial && ! -e weights ]] || { echo "Prior experiment found. Preserve it and use a new directory."; exit 1; }
export HF_HOME="$PWD/.hf" HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DOWNLOAD_TIMEOUT=180
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee gpu.txt
python3 -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Need Python 3.10–3.12"'
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
py=.venv/bin/python
"$py" -m pip install --no-cache-dir -r runpod_jobs/acl_requirements.txt
"$py" -m pip freeze > environment.txt
"$py" -c 'import torch, hf_olmo; assert torch.cuda.is_available(), "No GPU"; print(torch.cuda.get_device_name(0))'
"$py" -m src.acl_validation.source_data data
"$py" -m src.acl_validation.source_trial
test -s trial/effects.json
tar -czf source-results.tmp trial/*.json data/manifest.json gpu.txt environment.txt src/acl_validation/source_*.py hpc/*.sh
mv source-results.tmp source-results.tar.gz
echo "Done. Download source-results.tar.gz and retain trial/ and weights/ on durable storage."
