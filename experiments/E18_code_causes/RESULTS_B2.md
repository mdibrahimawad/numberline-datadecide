# E18 Stage B, Phase 2: which part of code raises β? (running write-up)

**Status: in progress.** This file is updated as each Phase-2 run finishes on the pod.
The final verdicts are applied only when both seeds of an arm are in.

## What this experiment is

The pilot ([RESULTS_B1.md](RESULTS_B1.md)) showed that continued pretraining with code
causes a higher β in the `eq` format. Start model: `DataDecide-dolma1_7-no-code-300M`.
Training: 300M tokens (1/3 arm data + 2/3 replay of the original no-code data).
The effect is E_code = β_eq(code) − β_eq(control) = +0.11 for seed 0 and +0.10 for seed 1,
mean **0.106**. Seed-to-seed noise is about 0.03.

Phase 2 keeps the same recipe but swaps the arm data for a *modified* code or text stream.
Each modification removes or adds one ingredient. Pre-registered rule
([PREREG_B.md](PREREG_B.md), [PREREG_C3_D1_B10.md](PREREG_C3_D1_B10.md)):

| Verdict | Rule (must hold in both seeds) |
|---|---|
| **reproduces** the code effect | E_arm ≥ 0.5 · E_code = 0.053, and E_arm > 0 |
| **removes** the code effect | E_arm ≤ 0.25 · E_code = 0.027 |
| partial | in between |

E_arm = β_eq(arm, seed s) − β_eq(control, seed s), at the end of training (t100).
The robust β is the mean over the middle layers and the median over 3 prompt seeds, with the copy filter on
(see [RESULTS_STAGE_A.md](RESULTS_STAGE_A.md)). The prose-format β is measured too, as a check.

## Arms

| Arm | What the arm data is | Question it answers |
|---|---|---|
| code_names | Code with **every number replaced by a made-up name** (no digits left in the arm) | Does code need its numbers to raise β? |
| code_resample | Code with every number redrawn at random from the code number pool | Do the numbers' positions/contexts matter, or only which numbers appear? |
| text_codemix | Plain text with code-pool numbers swapped in | Can code's number distribution alone (in text) raise β? |
| synth_ops | Synthetic English sentences with arithmetic operations | Does doing math on numbers raise β? |
| synth_count | Synthetic English counting sentences | Does seeing number sequences raise β? |
| math | Math web/papers (proof-pile-2, code-like documents removed) | Does math text act like code? |
| code_nospecial | Code with powers of 2 and 2^k−1 replaced by numbers of the same length | Do "special" code numbers (256, 1023, ...) matter? |
| text_shuffle | Plain text with numbers shuffled within each document | Is it number context in text? |
| text_eq | Plain text where each number n is written `name=n` | Is it the `key=value` layout around numbers? |

## Results so far (β_eq at end of training)

Controls: seed 0 = 0.392, seed 1 = 0.364. Code: seed 0 = 0.504, seed 1 = 0.464.

| Arm | Seed | β_eq t0 → t33 → t66 → t100 | E_arm (eq) | E / E_code | Prose β t100 (E prose) | α of mixture (OLS / MLE) |
|---|---|---|---|---|---|---|
| control | 0 | 0.374 → 0.377 → 0.437 → **0.392** | — | — | 0.932 | −1.195 / −1.096 |
| control | 1 | 0.374 → 0.296 → 0.342 → **0.364** | — | — | 0.911 | (same data recipe) |
| code | 0 | 0.374 → 0.414 → 0.502 → **0.504** | +0.111 | 1.05 | 0.912 (−0.02) | −1.150 / −1.140 |
| code | 1 | 0.374 → 0.462 → 0.464 → **0.464** | +0.100 | 0.94 | 0.794 (−0.12) | |
| code_names | 0 | 0.374 → 0.401 → 0.462 → **0.462** | **+0.070** | 0.66 | 0.850 (−0.08) | −1.100 / −1.098 |

### code_names, seed 0: done

- Code with **no numbers at all** in the arm still raises β_eq, by +0.070. That is 66% of the full code effect,
  above the 0.5 "reproduces" bar.
- The rise has the same timing as with real code: most of it comes between 1/3 and 2/3 of training.
- Prose β does not rise (0.85, slightly below control), the same as with real code.
- Because the arm has no numbers, the number statistics of the mixture come only from the replay part.
  The mixture's α_MLE (−1.098) is essentially the control's (−1.096), yet β still rises.
  So for this arm, the rise in β **is not explained by a change in α**.
- **Reading (one seed, so provisional):** most of the code effect seems to come from code's *structure*
  (dense symbol/`key=value` layouts, see [RESULTS_C3.md](RESULTS_C3.md)), not from the numbers inside code.
  Seed 1 is needed before this counts.

### Runs in progress

- code_resample s0: training. Mid-run check at t66 shows β_eq = 0.808, far above everything else so far.
  Treat this with care until t100 and seed 1 are in.
- text_codemix s0, synth_ops s0: data built, waiting for the GPU.

The data files for every arm (`results/e18/b/data_<arm>_s<seed>.json`) record the arm and mixture α and a text sample.
