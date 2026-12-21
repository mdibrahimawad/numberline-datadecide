# E18 Stage B, Phase 1 (pilot): does adding code raise β? **GO**

Pre-registration: [`PREREG_B.md`](PREREG_B.md) (frozen 8c78e2a). Code: `src/e18_stage_b.py`.
Data: `results/e18/b/{control,code}_s{0,1}/` (β npz at 0, 1/3, 2/3, all tokens; `summary.json`; `train_log.jsonl`),
`results/e18/b/data_*.json` (token counts, α, sample text), `results/e18/b_report.json`,
logs `results/e18/pod_logs/e18-b-*.log`. RunPod A100 80GB, 2026-12-20/21, about 11 GPU-hours.

**Design.** Start: the no-code 300M DataDecide model (final checkpoint, β_eq = 0.37). Continue training on
300M tokens: 2/3 replay of its own no-code training data + 1/3 arm data (control: more no-code text; code: real
starcoder code). 2 data seeds. AdamW, peak LR 3e-4, batch 64 × 2048.

## Robust β during training
| Run | 0 | 100M tokens | 200M | 300M (end) | final train loss |
|---|---|---|---|---|---|
| control, seed 0 | 0.37 | 0.38 | 0.44 | **0.39** | 2.97 |
| control, seed 1 | 0.37 | 0.30 | 0.34 | **0.36** | 2.99 |
| code, seed 0 | 0.37 | 0.41 | 0.50 | **0.50** | 2.45 |
| code, seed 1 | 0.37 | 0.46 | 0.46 | **0.46** | 2.49 |

Plain-English prompt (β_prose) at the end: control 0.93 / 0.91, code 0.91 / 0.79.

## Pre-registered decision
E = β_eq(code) − β_eq(control), same data seed: **+0.11 (seed 0), +0.10 (seed 1)**, mean +0.11.
Rule: GO if > 0 in both seeds and mean ≥ 0.05 → **GO** (Phase 2 queued: 9 arms × 2 seeds).
Noise scale: |control s0 − control s1| = 0.03.

## α of the training mixture (first 30M tokens)
α_OLS control −1.195, code −1.150 (Δ +0.045); α_MLE −1.096 vs −1.140 (Δ −0.044). Adding code moves α_OLS
slightly up and α_MLE down. These are tiny changes next to the β change.

## Reading
- **Causal evidence that code raises β.** Starting from the same no-code model and changing only one third of
  the new training tokens from text to code, β rises by about 0.1 in both seeds, 3× the control-to-control
  difference. That is about a quarter of the natural 300M gap (0.43) from about 1 % of the original training
  tokens (100M of code vs ~30B).
- **Only in the dense `=` format.** In plain English, β does not rise with code (−0.02 and −0.12). This matches
  Stage C, C3 and C4: what code changes is how numbers in tight symbol lists are represented.
- The rise happens mostly in the first two thirds (100–200M tokens) and then levels off.
