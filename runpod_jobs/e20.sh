#!/usr/bin/env bash
# E20 (second ARR review) on a 3-GPU pod. Run from the repo root inside tmux/setsid:
#   bash runpod_jobs/e20.sh > /workspace/e20.log 2>&1
# GPU g trains seed g of the three arms (control, joined commas, semicolons) with the semicolon and
# comma-space test prompts added at the start and the end; the inference jobs share the GPUs.
set -uo pipefail
source /workspace/venv-gpu/bin/activate
export HF_HOME=/workspace/hf_cache E18B_WORK=/workspace/e18b PYTHONUNBUFFERED=1
export E18B_OUT=results/e20/b E18B_EXTRA_CONDS=eqsemi,eqcsp E18B_EXTRA_TAGS=t000,t100 E18B_SAVE_TAGS=t100
L=/workspace/locks; mkdir -p $L /workspace/logs
ARMS="control code_commajoin code_semijoin"

build() { flock "$L/build_$1_$2" python -m src.e18_stage_b data --arm "$1" --seed "$2"; }
# anonymous Hugging Face downloads are rate limited: one build at a time (they share the window cache)
( for s in 0 1 2; do for a in $ARMS; do build "$a" "$s" >> "/workspace/logs/data_${a}_s$s.log" 2>&1; done; done
  touch /workspace/DATA_DONE ) &
retry() { for t in 1 2 3 4 5 6; do "$@" && return 0; echo "retry $t: $*"; sleep 240; done; return 1; }

for g in 0 1 2; do
  ( for a in $ARMS; do
      build "$a" "$g" >> "/workspace/logs/data_${a}_s$g.log" 2>&1
      CUDA_VISIBLE_DEVICES=$g python -m src.e18_stage_b train --arm "$a" --seed "$g" \
        > "/workspace/logs/train_${a}_s$g.log" 2>&1 || echo "FAILED train $a s$g"
    done; touch "/workspace/TRAIN_DONE_$g" ) &
done

# inference on the public DataDecide checkpoints, alongside training
( while [ ! -e /workspace/DATA_DONE ]; do sleep 30; done
  CUDA_VISIBLE_DEVICES=0 retry python -m src.e20_review recipes --formats prose,eqcsp > /workspace/logs/recipes.log 2>&1 \
    || echo "FAILED recipes"; touch /workspace/RECIPES_DONE ) &
( export CUDA_VISIBLE_DEVICES=1
  while [ ! -e /workspace/DATA_DONE ]; do sleep 30; done
  for step in nexttok controls probe; do
    retry python -m src.e20_review $step --models base,dd_code,base1b,dd_code1b > "/workspace/logs/$step.log" 2>&1 \
      || echo "FAILED $step"
  done; touch /workspace/BASE_DONE ) &

# after training: the same readouts on the trained arms, and the comma counts of their data
while [ "$(ls /workspace/TRAIN_DONE_* 2>/dev/null | wc -l)" -lt 3 ]; do sleep 60; done
python -m src.e18_stage_b report > /workspace/logs/report.log 2>&1
python -m src.e20_review corpus --runs control_s0,code_commajoin_s0,code_semijoin_s0 > /workspace/logs/corpus.log 2>&1 &
CK=$(for s in 0 1 2; do for a in $ARMS; do printf "ckpt:%s_s%s," "$a" "$s"; done; done); CK=${CK%,}
CUDA_VISIBLE_DEVICES=2 E20_TAG=ckpt python -m src.e20_review probe --models "$CK" > /workspace/logs/probe_ckpt.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 E20_TAG=ckpt python -m src.e20_review nexttok --models "$CK" > /workspace/logs/nexttok_ckpt.log 2>&1 &
wait
touch /workspace/ALL_DONE
