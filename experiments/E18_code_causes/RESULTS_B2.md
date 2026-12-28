# E18 Stage B, Phase 2: which part of code raises β?

**Status: done (2026-12-22).** 9 arms × 2 seeds of continued pretraining, plus the pilot's control and code runs.
GPUs: one A100 80GB (pilot, seed 0, three seed-1 runs) and two H100 80GB (eight seed-1 runs), RunPod.

All numbers on this page are recomputed from the committed runs by
`python -m src.e18_b2_analysis` (writes [`results/e18/b2_final.json`](../../results/e18/b2_final.json) and the four
figures below; tested in `tests/test_e18_b2_analysis.py`).

![Effect of each arm on β](../../results/e18/figures/fig_b2_effects.png)

*Change in β_eq vs the same seed's control at the end of training. Bar = mean of 2 seeds, dots = each seed;
blue = code layout. Dashed line = the pre-registered "reproduces" bar (half the code effect).*

## Final verdicts

E = β_eq(arm) − β_eq(control) of the same seed, at the end of training. Pre-registered rule (both seeds):
**reproduces** if E ≥ 0.053 (half the code effect, 0.106) in both; **removes** if E ≤ 0.027 in both; else **partial**.
Δα = mixture α of the arm run minus the control's (mean of the two seeds' data).

| Arm (what the 1/3 of new data is) | E seed 0 | E seed 1 | Mean | Verdict | Prose E (s0 / s1) | Δα_OLS | Δα_MLE |
|---|---|---|---|---|---|---|---|
| code (pilot) | +0.111 | +0.100 | +0.105 | **reproduces** | −0.02 / −0.12 | +0.046 | −0.045 |
| code_resample: code, numbers redrawn at random from code's numbers | +0.275 | +0.443 | **+0.359** | **reproduces** (3.4×) | −0.16 / −0.04 | +0.066 | −0.037 |
| code_nospecial: code, powers of 2 and 2^k−1 replaced | +0.107 | +0.121 | +0.114 | **reproduces** | −0.08 / −0.05 | +0.037 | −0.043 |
| text_shuffle: text, numbers shuffled within each document | +0.088 | +0.076 | +0.082 | **reproduces** | **+0.21 / +0.15** | −0.002 | −0.000 |
| code_names: code, every number replaced by a name | +0.070 | +0.044 | +0.057 | partial (≈ half) | −0.08 / −0.03 | +0.097 | −0.004 |
| text_eq: text, every number n written `name=n` | +0.001 | +0.041 | +0.021 | partial (≈ none) | +0.03 / −0.02 | −0.002 | +0.000 |
| synth_count: English counting sentences | −0.010 | +0.035 | +0.013 | partial (≈ none) | +0.03 / −0.01 | **−0.245** | −0.082 |
| math: proof-pile-2, code-like docs removed | −0.021 | +0.037 | +0.008 | partial (≈ none) | −0.04 / +0.07 | −0.014 | **−0.119** |
| synth_ops: English arithmetic sentences | +0.001 | +0.014 | +0.007 | **removes** | (no copying in prose) | −0.002 | −0.054 |
| text_codemix: text, numbers redrawn from code's numbers | −0.056 | −0.004 | −0.030 | **removes** | +0.07 / +0.07 | +0.070 | −0.034 |

Seed noise is about 0.03, so "partial (≈ none)" arms (means +0.008 … +0.021) are indistinguishable from no effect;
they miss "removes" only because one seed lands at +0.035 … +0.041.

### Pre-registered hypotheses ([PREREG_B.md](PREREG_B.md), [PREREG_C3_D1_B10.md](PREREG_C3_D1_B10.md))

| Hypothesis | Pre-registered test | Outcome | Verdict |
|---|---|---|---|
| H1 number frequencies / α | text_codemix reproduces and text_shuffle does not | the opposite: text_codemix removes, text_shuffle reproduces | **rejected** |
| H2 operations on numbers | synth_ops reproduces | removes | **rejected** |
| H3 counting order | synth_count reproduces | partial, mean +0.013 | **not supported** |
| H2/H3 inside code (relations between numbers) | code_resample does *not* reproduce | reproduces, 3.4× larger | **rejected**, and reversed: breaking the relations makes the effect larger |
| H4 number kinds / meaning | text_shuffle reproduces | reproduces (+0.088 / +0.076), and in prose too | **supported** |
| H5 code in general, not its numbers | code_names reproduces | partial, mean +0.057 (≈ half) | **partly supported** |
| H6 special constants | code_nospecial does not reproduce | reproduces fully | **rejected** |
| H7 the `=` format alone | text_eq reproduces | partial, mean +0.021 (≈ none) | **not supported** |
| H8 math, not code | math reproduces | partial, mean +0.008 (≈ none) | **not supported** |

### α across arms (pre-registered α-in-parallel test)

The pre-registered α criterion was: Spearman ρ(Δα, E) ≥ 0.6 across arms **and** text_codemix reproduces.
Both fail. Over the 10 arms, ρ(E, Δα_OLS) = 0.24 (p = 0.51) and ρ(E, Δα_MLE) = 0.24 (p = 0.51); over the 9 Phase-2
arms 0.18 and 0.30. The arms that move α the most (synth_count Δα_OLS −0.245, math Δα_MLE −0.119) have no effect,
and text_codemix has code's α and no effect. text_shuffle and code_names raise β with Δα_MLE ≈ 0.

![α change vs β change](../../results/e18/figures/fig_b2_alpha_vs_effect.png)

*Each dot is an arm: change in the training mix's α (x) against the change in β (y). Counting sentences move α the
most and β not at all; text with code's numbers has code's α shift and no β effect.*

### Reading

1. **Not the numbers' statistics.** Changing which numbers appear and how often (α) neither causes nor blocks the effect.
2. **Two routes to a less compressed number line, both confirmed on two seeds.**
   - *Code layout*: code raises β_eq; it keeps about half of that with no numbers at all (code_names), all of it
     without its special constants, and much more when its numbers are made random (code_resample). It acts on
     the packed `x=n` format only; prose β does not rise in any code arm.
   - *Numbers that do not fit their context*: plain text with its own numbers shuffled raises β in **both** formats.
3. **What the reproducing arms share** (later tested directly in S1, which did **not** support it, see
   [RESULTS_S1.md](RESULTS_S1.md)): numbers that cannot be predicted from their context (random in code,
   shuffled in text). The arms whose numbers stay predictable (counting, arithmetic, math, `name=n` text) do nothing.
   Working hypothesis: when a number cannot be guessed from context, the model must read its exact value, which
   keeps the number line linear. The open puzzle is text_codemix, also unpredictable but with code's mostly small
   numbers (36% are 0 or 1): replacing a text's numbers with tiny ones may remove the large numbers the line is
   measured on. A dose test (code numbers made gradually more random) would test the hypothesis directly.
4. **The `=` sign is not enough.** text_eq rises briefly early (0.59 at 1/3 of training, seed 0) and falls back.

### Limits
One base model (DataDecide no-code 300M), 300M tokens, 2 seeds; seed-1 runs of 8 arms trained on H100s while
the controls trained on an A100 (same code, data, seeds and bf16 settings).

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

## All runs (β_eq at 0, 1/3, 2/3 and all of training)

Controls: seed 0 = 0.392, seed 1 = 0.364. Code: seed 0 = 0.504, seed 1 = 0.464.

| Arm | Seed | β_eq t0 → t33 → t66 → t100 | E_arm (eq) | E / E_code | Prose β t100 (E prose) | α of mixture (OLS / MLE) |
|---|---|---|---|---|---|---|
| control | 0 | 0.374 → 0.377 → 0.437 → **0.392** | — | — | 0.932 | −1.195 / −1.096 |
| control | 1 | 0.374 → 0.296 → 0.342 → **0.364** | — | — | 0.911 | (same data recipe) |
| code | 0 | 0.374 → 0.414 → 0.502 → **0.504** | +0.111 | 1.05 | 0.912 (−0.02) | −1.150 / −1.140 |
| code | 1 | 0.374 → 0.462 → 0.464 → **0.464** | +0.100 | 0.94 | 0.794 (−0.12) | |
| code_names | 0 | 0.374 → 0.401 → 0.462 → **0.462** | **+0.070** | 0.66 | 0.850 (−0.08) | −1.100 / −1.098 |
| code_names | 1 | 0.374 → 0.379 → 0.405 → **0.408** | **+0.044** | 0.42 | 0.879 (−0.03) | |
| code_resample | 0 | 0.374 → 0.757 → 0.808 → **0.667** | **+0.275** | 2.59 | 0.774 (−0.16) | −1.132 / −1.132 |
| code_resample | 1 | 0.374 → 0.692 → 0.846 → **0.807** | **+0.443** | 4.18 | 0.871 (−0.04) | |
| text_codemix | 0 | 0.374 → 0.404 → 0.371 → **0.337** | **−0.056** | −0.53 | 0.997 (+0.07) | −1.127 / −1.129 |
| text_codemix | 1 | 0.374 → 0.293 → 0.348 → **0.360** | **−0.004** | −0.04 | 0.978 (+0.07) | |
| synth_count | 0 | 0.374 → 0.334 → 0.384 → **0.383** | **−0.010** | −0.09 | 0.965 (+0.03) | −1.442 / −1.179 |
| synth_count | 1 | 0.374 → 0.335 → 0.376 → **0.399** | **+0.035** | 0.33 | 0.903 (−0.01) | |
| math | 0 | 0.374 → 0.374 → 0.415 → **0.371** | **−0.021** | −0.20 | 0.890 (−0.04) | −1.210 / −1.214 |
| math | 1 | 0.374 → 0.365 → 0.387 → **0.401** | **+0.037** | 0.35 | 0.982 (+0.07) | |
| code_nospecial | 0 | 0.374 → 0.422 → 0.464 → **0.499** | **+0.107** | 1.01 | 0.856 (−0.08) | −1.151 / −1.137 |
| code_nospecial | 1 | 0.374 → 0.345 → 0.496 → **0.485** | **+0.121** | 1.14 | 0.866 (−0.05) | |
| synth_ops | 0 | 0.374 → 0.368 → 0.415 → **0.394** | **+0.001** | 0.01 | NaN (no-filter: 1.22) | −1.204 / −1.150 |
| synth_ops | 1 | 0.374 → 0.318 → 0.350 → **0.378** | **+0.014** | 0.13 | NaN (no-filter: 1.23) | |
| text_shuffle | 0 | 0.374 → 0.443 → 0.517 → **0.480** | **+0.088** | 0.83 | **1.137 (+0.21)** | −1.202 / −1.096 |
| text_shuffle | 1 | 0.374 → 0.322 → 0.446 → **0.440** | **+0.076** | 0.72 | **1.059 (+0.15)** | |
| text_eq | 0 | 0.374 → 0.587 → 0.455 → **0.394** | **+0.001** | 0.01 | 0.965 (+0.03) | −1.205 / −1.094 |
| text_eq | 1 | 0.374 → 0.362 → 0.408 → **0.406** | **+0.041** | 0.39 | 0.887 (−0.02) | |

![β over training](../../results/e18/figures/fig_b2_trajectories.png)

*β_eq at 0, 1/3, 2/3 and all of the 300M tokens. Blue = arm, grey = control; solid = seed 0, dashed = seed 1.
Code with random numbers separates from control within the first 100M tokens. text_eq seed 0 jumps at 1/3 and falls
back, which is why one checkpoint alone would mislead.*

![eq vs prose effect](../../results/e18/figures/fig_b2_eq_vs_prose.png)

*Effect on the packed `x=n` prompt (x) vs the plain-English prompt (y). The code arms raise β only in the packed
format (and lower it slightly in prose); text with shuffled numbers raises it in both.*

## Run notes (in the order the runs finished)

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

### code_resample, seed 0: done

- Code whose numbers are **redrawn at random** from the code number pool raises β_eq by **+0.275**:
  2.6 times the effect of real code, and the largest effect in the study so far.
- It rises fast: β_eq is already 0.76 at 1/3 of training (real code: 0.41). It then falls back a little, from 0.81 to 0.67.
- Prose β does not rise (0.77, below control 0.93), so like real code it acts on the eq format only.
- The arm's number *distribution* is almost the same as real code's (arm α_MLE −1.207 vs −1.237;
  share of 0/1 0.36 vs 0.39), and so is the mixture α (MLE −1.132 vs −1.140).
  What differs is only **which number sits in which place**. In real code, numbers follow from their context
  (`i=0`, `size=256`, line numbers count up). After resampling they don't.
- **Reading (one seed, provisional):** together with code_names, this points away from number frequencies (α)
  and towards *how predictable a number is from its context*. When numbers in `key=value` slots
  cannot be guessed from context, the model seems to keep a more linear (less compressed) number code.
  This is a new hypothesis that came out of the data, not a pre-registered one; seed 1 must confirm it.
  text_codemix (the same random numbers, but in plain text) will show whether the code layout is needed.

### code_resample, seed 1: done — verdict: **reproduces (both seeds)**

- Seed 1 confirms seed 0 and is even larger: β_eq 0.807 vs control 0.364, E = **+0.443** (seed 0: +0.275).
  Both seeds are far above the 0.053 bar, so by the pre-registered rule the arm **reproduces** the code effect,
  and is the strongest arm in the study.
- Prose β again does not rise (0.87 vs control 0.91).
- Note: this seed-1 run trained on an H100 (pod h1), while the controls trained on the A100. The training code,
  data, seed and bf16 settings are the same; small numerical differences between GPUs are far below a +0.44 effect.

### code_nospecial, seed 1: done — verdict: **reproduces (both seeds)**

- E = +0.121 (seed 0: +0.107). Both seeds clear the 0.053 bar. Code without powers of 2 and 2^k−1 gives the full
  code effect: the familiar programmer numbers are not the cause. Prose β does not rise (0.87).

### math, seed 1: done — verdict: **partial by the rule; effectively no effect**

- E = +0.037 (seed 0: −0.021). Seed 1 sits between the "removes" bar (0.027) and the "reproduces" bar (0.053),
  so by the pre-registered rule the arm is *partial*, not *removes*. The mean over seeds is +0.008, a third of the
  seed noise, and neither seed reproduces. Math text does not act like code.

### text_codemix, seed 1: done — verdict: **removes (both seeds)**

- E = −0.004 (seed 0: −0.056). Both seeds are under the 0.027 bar. Code's own number distribution, put into
  plain text, does nothing to β. This is the cleanest α-without-β result: the arm has code's α and no effect.

### synth_count, seed 1: done — verdict: **partial by the rule; effectively no effect**

- E = +0.035 (seed 0: −0.010); mean +0.012. Seed 1 sits just above the 0.027 "removes" bar, so the rule says
  *partial*, but neither seed is near the 0.053 "reproduces" bar. This arm moves α the most of any arm
  (mixture α_OLS −0.24 in both seeds) with no real change in β.

### text_eq, seed 0: done — the `key=value` layout alone does not do it

- Plain text where every number n is written as `name=n` gives **no rise** at the end: β_eq 0.394, E = +0.001.
- It spikes early (0.587 at 1/3 of training) and then falls back to control level. So the `=` layout in text gives
  a short-lived change that does not last, unlike code (whose rise holds to the end).
- **Reading (one seed):** surrounding numbers with `name=` is not enough. What code adds must be more than the
  `=` sign next to a number. One candidate is the dense, symbol-packed context *around* the numbers (brackets,
  commas, operators); another is that code's numbers are less predictable from their context than text's.

### text_shuffle, seed 1: done — verdict: **reproduces (both seeds)**

- E = +0.076 (seed 0: +0.088). Both seeds clear the 0.053 bar, so plain text with its numbers shuffled within each
  document reproduces most of the code effect without any code. Prose β rises again (+0.15; seed 0 +0.21),
  which no code arm does. α is unchanged (Δα_OLS +0.003, Δα_MLE −0.001).
- So the surprise holds: there are two routes to a less compressed number line, code layout (eq format only) and
  numbers that do not fit their context (both formats).

### synth_ops, seed 1: done — verdict: **removes (both seeds)**

- E = +0.014 (seed 0: +0.001). Both seeds are under the 0.027 bar: arithmetic sentences in English do not raise
  eq β. As in seed 0 the model stops copying in prose (copy-filtered prose β is NaN; without the filter 1.23).
  The evaluation fallback added after the seed-0 crash worked as intended.

### code_names, seed 1: done — verdict: **partial (about half the code effect)**

- E = +0.044 (seed 0: +0.070). Seed 1 is between the "removes" (0.027) and "reproduces" (0.053) bars, so by the
  pre-registered rule the arm is **partial**. Mean over seeds +0.057, about 54% of the code effect (0.106).
- So code with no numbers at all keeps about half of what code does. The other half needs numbers inside the code
  layout, and code_resample shows that unpredictable numbers there make it much larger.
- Δα_MLE ≈ 0 again (−0.006): β moves with α unchanged.

### Arm α values (measured on 30M tokens of each stream)

| Stream | Arm α OLS | Arm α MLE | Arm share of 0/1 | Mixture α OLS | Mixture α MLE |
|---|---|---|---|---|---|
| control (replay) | −1.201 | −1.091 | 0.13 | −1.195 | −1.096 |
| code | −1.043 | −1.237 | 0.39 | −1.150 | −1.140 |
| code_names | (no numbers) | | 0.00 | −1.100 | −1.098 |
| code_resample | −0.889 | −1.207 | 0.36 | −1.132 | −1.132 |
| text_codemix | −0.878 | −1.208 | 0.36 | −1.127 | −1.129 |
| synth_ops | −1.275 | −1.158 | 0.31 | −1.204 | −1.150 |
| synth_count | −1.550 | −1.189 | 0.21 | −1.442 | −1.179 |
| math | −1.183 | −1.401 | 0.42 | −1.210 | −1.214 |
| code_nospecial | −1.085 | −1.230 | 0.40 | −1.151 | −1.137 |
| text_shuffle | −1.201 | −1.091 | 0.13 | −1.202 | −1.096 |

code_resample and text_codemix get nearly the same number distribution, so if they give different β,
the number distribution (α) can't be what explains it.

### text_codemix, seed 0: done

- Plain text with the **same random code-pool numbers** swapped in gives **no rise**: β_eq ends at 0.337,
  0.056 *below* control (−0.53 of the code effect, under the 0.027 "removes" bar).
- Prose β is a little higher than control (+0.07), the opposite of the code arms.
- This arm and code_resample have almost the same number distribution (arm α_MLE −1.208 vs −1.207,
  mixture α_MLE −1.129 vs −1.132). One gives +0.275 and the other −0.056.
- **Reading (one seed, provisional):** the number distribution (α) alone does nothing. The rise needs the
  **code layout around the numbers**. Taken with code_names (code with no numbers: +0.07), the picture so far is:
  the code layout is the active ingredient, and unpredictable numbers inside that layout make it much stronger.

### synth_count, seed 0: done

- Synthetic English counting sentences ("Number 9 is followed by number 10. Floor 10, floor 11, ...")
  give **no rise**: β_eq 0.383 vs control 0.392 (E = −0.010, below the "removes" bar).
- This arm changes the number statistics the most of any arm: the mixture α_OLS moves from −1.195 to −1.442
  (Δ = −0.25, five times the change real code makes), and α_MLE from −1.096 to −1.179. Yet β does not move.
- **Reading (one seed, provisional):** a big change in α with no change in β. This is a second case,
  after text_codemix, where α and β come apart under intervention. Seeing many ordered number sequences
  in English does not do what code does.

### code_nospecial, seed 0: done

- Code with the "special" numbers (powers of 2 like 256 and 1024, and 2^k−1 like 255 and 1023) replaced by other
  numbers of the same length gives the **full code effect**: β_eq 0.499 vs control 0.392 (E = +0.107, 1.01 × E_code).
- Prose β does not rise (0.86), the same as real code. The mixture α is the same as real code's.
- **Reading (one seed, provisional):** the familiar programmer numbers are not what raises β. Together with
  code_names (no numbers: +0.07) and code_resample (random numbers: +0.275), this rules out "special code numbers"
  as the cause.

### math, seed 0: done

- Math web pages and papers (proof-pile-2 with code-like documents removed) give **no rise**:
  β_eq 0.371 vs control 0.392 (E = −0.021, below the "removes" bar). Prose β is also flat (0.89).
- Math moves the mixture α_MLE more than code does (−1.214 vs control −1.096; code −1.140), yet β stays put.
- **Reading (one seed, provisional):** math text, full of numbers and equations, does not act like code.
  So "more numbers" or "more `=` signs" is not enough. This fits C3, where the plain `=` sign was not what mattered.

### synth_ops, seed 0: done (second try)

- Synthetic English arithmetic sentences give **no rise**: β_eq 0.394 vs control 0.392 (E = +0.001).
- The model stops copying numbers in prose after this training (it answers "107 is" with "not equal to 0..."),
  so the copy-filtered prose β can't be measured (NaN). Without the copy filter, prose β is 1.22.
- The first try crashed at 2/3 of training for exactly this reason (0 of 3000 prose prompts kept, then the β code
  failed on an empty list). Fix: when the copy filter keeps almost nothing, the format is recorded as NaN and also
  measured without the copy filter (`prose_nf`). The run was restarted from scratch as job `e18-b2-synth_ops-s0-v2`.
- **Reading (one seed, provisional):** doing arithmetic on numbers in English does not raise eq β either.

### text_shuffle, seed 0: done — an exception to the code-layout pattern

- Plain text (no code) whose numbers are **shuffled within each document** raises β_eq by **+0.088**
  (0.83 of the code effect, above the 0.053 "reproduces" bar). It is the only non-code arm to do so.
- Unlike every code arm, it also raises **prose β strongly** (1.137 vs control 0.932, +0.21).
- α is unchanged (mixture α OLS −1.202 / MLE −1.096 vs control −1.195 / −1.096): the same numbers, in new places.
- **Reading (one seed, provisional):** code layout is not the only route. Text whose numbers no longer fit their
  context also lowers compression, in both formats. This fits the predictability idea from code_resample:
  when a number cannot be guessed from its context, the model keeps a more linear number line.
  It sits badly with text_codemix (random code-pool numbers in text: −0.056). One difference: shuffling keeps each
  document's own numbers (their size and spread), while text_codemix swaps in code's mostly small numbers
  (36% are 0 or 1). The seed-1 runs of both arms decide whether this difference is real.

### text_eq, seed 1: done — verdict: **partial by the rule; effectively no effect**

- E = +0.041 (seed 0: +0.001); mean +0.021. Seed 1 has no early spike (0.362 at 1/3 of training). Neither seed
  reaches the 0.053 bar, so H7 (the `=` format alone) is not supported.

The data files for every arm (`results/e18/b/data_<arm>_s<seed>.json`) record the arm and mixture α and a text sample.
