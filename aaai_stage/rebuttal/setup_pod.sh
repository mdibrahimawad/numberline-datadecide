#!/usr/bin/env bash
# Pod-side setup (run by rebuttal/launch.sh). Usage: bash setup_pod.sh vllm,olmo
#   venv-vllm  vLLM (continuous batching) + this repository's analysis deps
#   venv-olmo  the DataDecide stack (torch 2.6, transformers 4.49, ai2-olmo 0.6.0) for hf_olmo,
#              Falcon-RW, BTLM and Crystal remote code; also clones numberline-datadecide @ 99e3921
set -euo pipefail
ENVS="${1:?usage: setup_pod.sh vllm,olmo}"
export HF_HOME=/workspace/hf_cache
mkdir -p "$HF_HOME" /workspace/out
command -v tmux >/dev/null && command -v rsync >/dev/null || \
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux rsync >/dev/null)

if [[ ",$ENVS," == *",vllm,"* ]] && [ ! -x /workspace/venv-vllm/bin/python ]; then
  echo "[setup] venv-vllm"
  python3 -m venv /workspace/venv-vllm
  /workspace/venv-vllm/bin/pip install -q --upgrade pip
  # vllm 0.11 breaks with transformers 5 (tokenizer API), so pin <5
  /workspace/venv-vllm/bin/pip install -q "vllm==0.11.0" "transformers>=4.56,<5" "scikit-learn>=1.4" "scipy>=1.11" "pandas>=2.0" \
      sentencepiece protobuf accelerate hf_transfer
  /workspace/venv-vllm/bin/python -c "import vllm, torch; assert torch.cuda.is_available(); print('[setup] vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
fi

if [[ ",$ENVS," == *",olmo,"* ]] && [ ! -x /workspace/venv-olmo/bin/python ]; then
  echo "[setup] venv-olmo (numberline-datadecide stack)"
  [ -d /workspace/dd ] || git clone -q https://github.com/mdibrahimawad/numberline-datadecide.git /workspace/dd
  git -C /workspace/dd checkout -q 99e3921
  (cd /workspace/dd && bash runpod_jobs/setup.sh gpu)
  ln -sfn /workspace/venv-gpu /workspace/venv-olmo
  /workspace/venv-olmo/bin/pip install -q sentencepiece protobuf
fi

for py in /workspace/venv-vllm/bin/python /workspace/venv-olmo/bin/python; do
  [ -x "$py" ] && (cd /workspace/nl && "$py" -c "import rebuttal.probe, rebuttal.comparison; print('[setup] rebuttal imports ok:', '$py')")
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "[setup] deadline: $(date -d @"$(cat /workspace/DEADLINE_EPOCH)" 2>/dev/null || echo unknown)"
