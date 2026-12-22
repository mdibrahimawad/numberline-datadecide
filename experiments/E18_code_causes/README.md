# E18: does code cause less number-line compression, and what about code does it?

**Question.** Across the 25 DataDecide 1B models, robust β (less compression = higher β) tracks the share of
code in the training data (r = 0.91), and nothing else about the numbers (counts, α, co-occurrence, usage
context, efficient coding: E05, E07, E16, E17) adds anything once code share is controlled. E18 asks:
(1) is this causal, i.e. does removing code from the *same* recipe lower β? and (2) which property of code
does it (hypotheses H1–H8 in [`PLAN.md`](PLAN.md))?

**Status: done (2026-12-22).** Start with [`SUMMARY.md`](SUMMARY.md). Stage A (2026-12-20), Stage C, C3, C4, D1, H1, P1 (2026-12-21), Stage B pilot and Phase 2 (9 arms × 2 seeds, 2026-12-22).

| File | What |
|---|---|
| [`SUMMARY.md`](SUMMARY.md) | **the answer**: all stages in one page, B2 verdicts, what it means for the α–β result |
| [`RESULTS_B2.md`](RESULTS_B2.md) | B2: 9 arms × 2 seeds, final verdicts, hypothesis table, α across arms, every run |
| [`PREREG_S1.md`](PREREG_S1.md), [`RESULTS_S1.md`](RESULTS_S1.md) | S1: number surprise of every arm vs its β effect: against (ρ = −0.33) |
| [`PLAN.md`](PLAN.md) | hypotheses H1–H8, all stages, α-in-parallel rule, costs |
| [`PREREG_A1_A2.md`](PREREG_A1_A2.md) | A1/A2 pre-registration (frozen 86549fc) |
| [`PREREG_A3_A4.md`](PREREG_A3_A4.md) | A3/A4 pre-registration (frozen 98bf22f) |
| [`RESULTS_STAGE_A.md`](RESULTS_STAGE_A.md) | Stage A results, all numbers |
| [`PREREG_C.md`](PREREG_C.md) | Stage C (prompt format, no copy filter), frozen before running |
| [`RESULTS_STAGE_C.md`](RESULTS_STAGE_C.md) | Stage C results |
| [`PREREG_C3_D1_B10.md`](PREREG_C3_D1_B10.md) | C3 (which part of `=`), D1 (`=` exposure in the data), arm 10, frozen before running |
| [`PREREG_C4_H1.md`](PREREG_C4_H1.md) | C4 (JSON/CSV/LaTeX; code vs prose context before the prompt) and H1 (counting behaviour), frozen before running |
| [`RESULTS_B1.md`](RESULTS_B1.md) | B pilot: adding code to the no-code 300M model raises β_eq by +0.11 / +0.10 (2 seeds) vs text; not in prose. GO |
| [`RESULTS_C3.md`](RESULTS_C3.md) | C3: not the `=` sign; no-code models are compressed in dense symbol lists without spaces (`5=5,` and `5:5,`), near-linear with spaces or new lines |
| [`RESULTS_C4.md`](RESULTS_C4.md) | C4: LaTeX gap present (small), JSON/CSV absent; a Python paragraph before the prompt raises no-code β in 9/9 models (≈ +0.1); prose context lowers both |
| [`RESULTS_H1.md`](RESULTS_H1.md) | H1: code models count better with 4-digit numbers (9/9 pairs), in both formats alike |
| [`RESULTS_D1.md`](RESULTS_D1.md) | D1: `=` exposure in the data predicts β weakly among no-code recipes (ρ = 0.41, p = 0.046), far too small to explain code |
| [`RESULTS_P1.md`](RESULTS_P1.md) | P1 (exploratory): the `=` compression is geometry, not information loss |
| [`IDEAS.md`](IDEAS.md) | idea bank: 30 more experiments from 7 angles (format, probing, data attribution, mixtures, natural experiments, behaviour, semantics) |
| [`PREREG_B.md`](PREREG_B.md) | Stage B (continued pretraining, 10 arms), frozen before training |

## Stage B headline (2026-12-22)
| Arm (1/3 of 300M training tokens) | Effect on β_eq (seed 0 / seed 1) | Verdict |
|---|---|---|
| code (pilot) | +0.111 / +0.100 | reproduces |
| code, numbers random | +0.275 / +0.443 | reproduces (3.4×) |
| code, no powers of 2 | +0.107 / +0.121 | reproduces |
| text, numbers shuffled | +0.088 / +0.076 | reproduces (prose too) |
| code, no numbers | +0.070 / +0.044 | partial (≈ half) |
| text `name=n`, counting, math | ≤ +0.041 each, means +0.008 … +0.021 | partial (≈ none) |
| arithmetic sentences, text with code's numbers | +0.001 / +0.014; −0.056 / −0.004 | removes |

α does not track the effect across arms (ρ = 0.24); H1 (α), H2, H6 rejected; H4 supported; H5 partly.

## Stage A headline

| Part | Test | Verdict |
|---|---|---|
| **A1** | same recipe with vs without code, 5 sizes × 3 training seeds | **REPLICATES**: β(code) > β(no code) in 12/15 pairs, p = 0.018; 3/3 seeds at 300M and 1B |
| A2 | when during training (150M) | gap small at step 5000 (0.08), ~0.25 from 1/3 of training on |
| A3 | one number alone, in code lines vs sentences (no copying) | gap absent (code model not higher in 2/3 seeds, both contexts) |
| A4 | "which is larger" few-shot | uninformative: all 1B models near chance |
| α | dolma1_7 vs no-code training data | α_OLS −1.47 vs −1.57 (moves with code); α_MLE −1.128 vs −1.112 (does not) |

## Stage C headline (2026-12-21)
| Test | Result |
|---|---|
| standard prompt, no copy filter (same prompts for both models) | gap stays: 14/15 pairs, p = 0.0005 |
| plain-English copy prompt | MIXED: 11/15, mean gap +0.06 (standard +0.23) |
| arrow-list copy prompt | MIXED: 10/15 |

Code models have β ≈ 1 in every format. No-code models are compressed (≈ 0.5) **only in the `n=` format**
and near-linear (≈ 0.9–1.0) in plain English. The code effect is mainly about numbers in `x=n` contexts.

**Reading (after Stage A).** Removing code causally lowers β (matched recipes, replicated over training seeds). But the gap
is seen with the standard β prompt `a=a,b=b,c=c,n=` (which itself looks like code) and not when a number
is read alone. Stage C tests whether the gap survives a plain-English copy prompt and identical prompts
(no copy filter) before the training experiments of Stage B.

## How to run
```bash
# on a GPU (RunPod pod agent, see docs/runpod.md and runpod_jobs/queue.json)
python -m src.e18_stage_a run --part a1 --device cuda
python -m src.e18_stage_a run --part a2 --device cuda
python -m src.e18_context_behaviour run --models a34 --device cuda
python -m src.e18_context_behaviour run --models all25 --device cuda
python -m src.e18_stage_c run --models a1 --device cuda      # Stage C
python -m src.e18_stage_c run --models all25 --device cuda
python -m src.e18_stage_b train --arm control --seed 0 --device cuda   # Stage B, one run (builds its data)
# reports (seconds, CPU, from committed results)
python -m src.e18_stage_a report            # -> results/e18/report.json
python -m src.e18_context_behaviour report  # -> results/e18/a34_report.json
python -m src.e18_stage_c report            # -> results/e18/c_report.json
python -m src.e18_stage_b report            # -> results/e18/b_report.json
```

## Outputs (`results/e18/`)
| Path | Contents |
|---|---|
| `a1/<recipe>__<size>__<seed>.{npz,json}` | per-prompt targets, groups, top-5 PCA scores per layer (3 prompt seeds); copy-filter stats |
| `a2/<recipe>__150M__default__step<N>.{npz,json}` | same, 8 training checkpoints per recipe |
| `a34/<recipe>__1B__<seed>.json` | A3 β in code / text context, A4 accuracy per digit length |
| `report.json`, `a34_report.json` | robust β per model, A1 pairs and sign test, A2 rows, α per recipe; A3/A4 tests |
| `c/<condition>/<model>.{npz,json}` | Stage C: same as `a1/` for prompts `prose`, `arrow` and `eqnf` (no copy filter) |
| `b/<arm>_s<seed>/` | Stage B run: `eq_t*.npz`, `prose_t*.npz` (β at 0, 1/3, 2/3, all tokens), `summary.json`, `train_log.jsonl` |
| `b/data_<arm>_s<seed>.json` | Stage B data: token counts, α (OLS, MLE) of the arm data and the mixture, sample text |
| `pod_logs/*.log` | full logs of the RunPod jobs |
