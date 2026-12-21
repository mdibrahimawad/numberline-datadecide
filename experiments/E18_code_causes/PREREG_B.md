# E18 Stage B: which property of code raises β? Training experiments. Pre-registration

Status: **frozen before any Stage B model was trained** (the commit that adds this file).
Code: `src/e18_stage_b.py`. Plan: [`PLAN.md`](PLAN.md). The Stage C result (prompt format) does not
change this design. It only decides how the `prose` β is read (see PREREG_C, "Consequences").

## Design
- **Start model:** `allenai/DataDecide-dolma1_7-no-code-300M`, step 45787, training seed default (final).
  A1: 300M is the smallest size where removing code lowered β in 3/3 training seeds (Δ = +0.43 on average).
- **Continued pretraining**, one run per (arm, data seed):
  - 300M tokens: 2/3 replay of the no-code recipe's own training windows (identical in every arm), 1/3 arm data.
  - Sequences of 2048 tokens, shuffled by the data seed.
  - AdamW (0.9, 0.95, wd 0.1), peak LR 3e-4, 2% warmup, cosine to 10%, batch 64 × 2048 tokens,
    bf16 autocast, grad clip 1.0.
- **Measured at 0, 1/3, 2/3 and all of the tokens:** robust β with the standard prompt (`eq`, primary) and
  the plain-English prompt (`prose`). Same protocol as Stage A: 3 prompt seeds, copy filter, inside-length
  bands, layers 5–11, median over prompt seeds.
- **α in parallel:** α_OLS and α_MLE of the integers 0–10000 in the arm data and in the whole mixture
  (first 30M tokens of each).

| Arm | 1/3 of the tokens is … | Tests |
|---|---|---|
| 0 control | more no-code text (other windows of the same recipe) | baseline |
| 1 code | real code (starcoder, as in dolma1_7) | does adding code raise β? |
| 2 code_names | code, every number literal → a made-up name (no numbers left) | H5: code helps without its numbers |
| 3 code_resample | code, every number → a random draw of code's own numbers | relations between numbers (H2/H3) |
| 4 text_codemix | no-code text, every number → a random draw of code's numbers | H1: code's number frequencies / α |
| 5 synth_ops | English sentences comparing, adding, subtracting numbers | H2: operations |
| 6 synth_count | English counting, steps, lists, "item i of n" | H3: counting order |
| 7 math | proof-pile-2 documents that are not code (mostly arXiv LaTeX, web math; the folder names do not match the contents, so code-like documents are filtered out) | H8: math, not code |
| 8 code_nospecial | code, powers of two (and 2^k − 1) → other numbers | H6: special constants |
| 9 text_shuffle | no-code text, numbers shuffled within each document | H4: number kinds / meaning, same frequencies |

Numbers drawn for arms 3–6 come from one pool: every integer literal ≤ 10^6 in 40 random code windows.

## Phase 1: pilot (arms 0, 1 × data seeds 0, 1)
Effect E = β_eq(arm, all tokens) − β_eq(control, all tokens) for the same data seed.
- **GO** (run the full set) if E_code > 0 in both data seeds and the mean E_code ≥ 0.05.
- **EXTEND** otherwise. Rerun arms 0 and 1 with 1B tokens (same seeds) and apply the same rule once more.
  If it still fails, **STOP**: short continued pretraining does not move β. Stage B is reported as a null
  result and the arms are not run.
- Noise scale (descriptive): |β_eq(control s0) − β_eq(control s1)|.

## Phase 2: all arms (2–9 × data seeds 0, 1), run only after GO
E_k = mean over the 2 seeds of β_eq(arm k) − β_eq(control). E_code is from the pilot.
- **Reproduces the code effect:** E_k ≥ 0.5 · E_code and the effect is > 0 in both seeds.
- **Removes it (relative to real code):** E_k ≤ 0.25 · E_code.
- **Partial:** anything between.

| Hypothesis | Supported if |
|---|---|
| H5 code in general, not its numbers | arm 2 (code_names) reproduces |
| relations between numbers matter (H2/H3 in code) | arm 3 (code_resample) does not reproduce |
| H1 frequencies / α | arm 4 (text_codemix) reproduces and arm 9 (text_shuffle) does not |
| H2 operations | arm 5 (synth_ops) reproduces |
| H3 counting order | arm 6 (synth_count) reproduces |
| H8 math | arm 7 (math) reproduces |
| H6 special constants | arm 8 (code_nospecial) does not reproduce |
| H4 number kinds / meaning | arm 9 (text_shuffle) reproduces (same frequencies, kinds broken) |

- **α test (secondary):** over the 10 arms (seed means), Spearman(Δα_OLS of the mixture vs control, E_k) and
  the same for α_MLE. "α drives β" is supported if ρ ≥ 0.6 for one of them **and** arm 4 reproduces.
- Every effect is also reported for the `prose` β and at 1/3 and 2/3 of the tokens (dose).
- Training loss (final, on the run's own data) is reported per arm, so that "the arm broke the model" can be
  told apart from "the arm changed β".

## Not tested here (and why)
- H7 (number format next to symbols): this is a property of the test prompt, so Stage C covers it.
- Training from scratch: about 30B tokens per 300M run, too costly for 10 arms.

## Addendum (2026-12-21)
Arm 10 `text_eq` (no-code text with every number written as `name=n`) added to Phase 2. See
[`PREREG_C3_D1_B10.md`](PREREG_C3_D1_B10.md) for its prediction (H7: the `=` format alone).
