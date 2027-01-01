#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
phase=${1:-pilot}
[[ "$phase" == pilot || "$phase" == full ]] || exit 2
sha256sum --quiet -c SHA256SUMS
mkdir -p output
exec 9>output/.lock
flock -n 9 || exit 3
cap=$(python3 - <<'PY'
import os, math
rate,available,seconds=map(lambda k:float(os.environ[k]),['HOURLY_USD','AVAILABLE_USD','MAX_SECONDS'])
if not (0<rate<100 and 3<available<10000 and 60<=seconds<=86400):raise ValueError('Confirm live all-in rate, remaining credit and time cap')
cap=int(min(seconds,3600*(min(available,25)-3)/rate))
if cap<60:raise ValueError('insufficient budget')
print(cap)
PY
)
export phase
trap 'tar -czf run-export.tar.gz output && sha256sum run-export.tar.gz' EXIT
timeout -k 20s "${cap}s" bash -euc '
python3 -c "import sys; assert sys.version_info[:2]==(3,12)"
python3 -m venv .runenv
source .runenv/bin/activate
python -m pip install --disable-pip-version-check torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --disable-pip-version-check -r next/requirements.txt
python -m pip check
nvidia-smi
python -m next.worker "$phase" output
' 2>&1 | tee -a output/worker.log
