#!/usr/bin/env bash
# E21 (third ARR review) on a 3-GPU pod, from the repo root inside setsid:
#   bash runpod_jobs/e21.sh > /workspace/e21.log 2>&1
# A: code_shuffle seeds 0-2 and code_resample seed 2 (300M continued pretraining).
# B: fixed-direction beta on 5 prompt seeds for the public models of Table 14.
set -uo pipefail
source /workspace/venv-gpu/bin/activate
export HF_HOME=/workspace/hf_cache E18B_WORK=/workspace/e18b PYTHONUNBUFFERED=1
export E18B_OUT=results/e21/b E18B_SAVE_TAGS=none
[ -s /workspace/hf_token ] && export HF_TOKEN=$(cat /workspace/hf_token)
L=/workspace/locks; mkdir -p $L /workspace/logs
retry() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*"; sleep 240; done; return 1; }
build() { flock "$L/build_$1_$2" python -m src.e18_stage_b data --arm "$1" --seed "$2"; }
train() { build "$1" "$2" >> "/workspace/logs/data_$1_s$2.log" 2>&1
          CUDA_VISIBLE_DEVICES=$3 python -m src.e18_stage_b train --arm "$1" --seed "$2" \
            > "/workspace/logs/train_$1_s$2.log" 2>&1 || echo "FAILED train $1 s$2"; }
# fixed-direction readouts only (no PC1 leak formats), 5 prompt seeds, one output file per job
leak() { local tag=$1 gpus=$2; shift 2
         for m in "$@"; do CUDA_VISIBLE_DEVICES=$gpus E19_OUT=results/e21 E19_SEEDS=45,46,47,48,49 \
           retry python -m src.e19_mech leak --models "$m" --formats "" --fixed-formats eq,eqcsp,eqsemi --tag "$tag" \
           >> "/workspace/logs/leak$tag.log" 2>&1 || echo "FAILED leak $m"; done; }

# anonymous Hugging Face downloads are rate limited: data builds one at a time
( for a in "code_shuffle 0" "code_shuffle 1" "code_shuffle 2" "code_resample 2"; do build $a >> /workspace/logs/data.log 2>&1; done
  touch /workspace/DATA_DONE ) &

( train code_shuffle 0 0; train code_resample 2 0; touch /workspace/TRAIN_DONE_0 ) &
( train code_shuffle 1 1; touch /workspace/TRAIN_DONE_1 ) &
( train code_shuffle 2 2; touch /workspace/TRAIN_DONE_2 ) &

# small public models share GPU 1 with its training run (fp32, as in Table 14)
( leak _small 1 base dd_code allenai/DataDecide-dolma1_7-no-code-1B@step69369-seed-default \
    allenai/DataDecide-dolma1_7-1B@step69369-seed-default EleutherAI/pythia-410m gpt2-medium EleutherAI/pythia-1.4b \
    Qwen/Qwen2.5-1.5B allenai/OLMo-2-0425-1B
  touch /workspace/SMALL_DONE ) &

# 7-14B on GPU 2 once its training run is done (fp32)
( while [ ! -e /workspace/TRAIN_DONE_2 ]; do sleep 30; done
  leak _mid 2 Qwen/Qwen2.5-7B EleutherAI/pythia-6.9b allenai/OLMo-2-1124-7B EleutherAI/pythia-12b \
    allenai/OLMo-2-1124-13B Qwen/Qwen2.5-14B
  touch /workspace/MID_DONE ) &

# gated models, if a token was provided: small ones on GPU 0 after its two runs
( if [ -n "${HF_TOKEN:-}" ]; then
    while [ ! -e /workspace/TRAIN_DONE_0 ]; do sleep 30; done
    leak _gated 0 meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B meta-llama/Llama-3.1-8B google/gemma-2-9b
  fi; touch /workspace/GATED_DONE ) &

# 32B-72B in bf16 across GPUs 1 and 2 once both are free
while [ ! -e /workspace/SMALL_DONE ] || [ ! -e /workspace/MID_DONE ] || [ ! -e /workspace/TRAIN_DONE_1 ]; do sleep 60; done
export E19_DTYPE=bfloat16 E19_DEVICE_MAP=auto
leak _huge 1,2 Qwen/Qwen2.5-32B allenai/OLMo-2-0325-32B Qwen/Qwen2.5-72B
[ -n "${HF_TOKEN:-}" ] && leak _huge 1,2 meta-llama/Llama-3.1-70B
while [ ! -e /workspace/GATED_DONE ] || [ ! -e /workspace/TRAIN_DONE_0 ]; do sleep 60; done
touch /workspace/ALL_DONE
