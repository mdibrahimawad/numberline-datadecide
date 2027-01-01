# Results

[RunPod problems 3, 4 and 6](results/acl_validation/next/) · [H1 source study](results/acl_validation/sources/). Both records postdate the five-page evidence summary.

**Historical results.** These estimates use multiple protocols. For ACL writing use the [current experiment record](paper/acl/validated/evidence.pdf) and [claim guide](README.md). The [follow-up index](experiments/acl_validation/FOLLOWUPS.md) includes all later RunPod results, negative findings and audits.

All results, organised by question. β = compression of the number line: β = 1 is logarithmic,
lower is more compressed, and higher is closer to linear. "Pre-registered" means the prediction and
the decision rule were written down before the run (the paper says "planned"; see
`experiments/PLANS_AND_DEVIATIONS.md` for how far the timing can be checked). Everything else is exploratory.

Contents
1. [Measuring β](#1-measuring-β)
2. [Does number frequency explain β? (correlational)](#2-does-number-frequency-explain-β)
3. [The shape of number representations](#3-the-shape-of-number-representations)
4. [Does code cause less compression? (causal)](#4-does-code-cause-less-compression)
5. [Which part of code? The joined comma](#5-which-part-of-code-the-joined-comma)
6. [Where in the model? Mechanism](#6-where-in-the-model)
7. [Does it generalise beyond our models?](#7-does-it-generalise)
8. [Does it change behaviour?](#8-does-it-change-behaviour)
9. [Summary of verdicts](#9-summary-of-verdicts)

---

## 1. Measuring β

| Finding | Number |
|---|---|
| Range across the 25 DataDecide 1B recipes | 0.52–1.18 (fixed layer); 0.55–1.38 (each model's own layer) |
| Measurement noise (prompt seeds) | ±0.015 |
| Every model has a clear monotone number line | Spearman ρ(PC1, n) ≥ 0.90 |
| The layer choice matters | correlations with data properties change from layer to layer; robust β (averaged over layers 5–11 by depth, 3 prompt seeds, length bands, copy filter) is used from E17 on |

---

## 2. Does number frequency explain β?

Correlational tests across the 25 DataDecide recipes (same model, different data).

| Test | Result | Verdict |
|---|---|---|
| α (OLS) vs β, all 25 | r = +0.56 (p = 0.003); +0.75 at layer 8 | correlates |
| α (MLE) vs β | p = 0.32 | no relation |
| α within recipe families | relation disappears | driven by the Dolma math/code recipes |
| Same α, different β | up to 0.4 apart | α cannot be the whole story |
| Rarely-seen count R (numbers seen < 4000 times) | ρ = −0.73 in-sample | **falsified out of sample** |
| **Out-of-sample (Paloma, 6 models, pre-registered)** | no frozen formula transfers; α closest (MAE 0.19 vs a 0.15 bar); R predicts 2–2.6, measured 0.8–1.0 | **not supported** |
| Efficient coding (infomax, q = ½) | predicts the average level (0.64 vs 0.72), not the differences; r ≈ 0.75 over 25 but 0.01 with code controlled, −0.06 in the 18 no-code recipes | **not supported (pre-registered)** |
| Number co-occurrence and usage context | only code markers track β; once code is controlled, or within the 18 no-code recipes, no better than shuffled β | **not supported (pre-registered)** |
| Share of code in training data | **r = 0.91 with robust β** | the only variable that explains β |

**Reading.** Every frequency-based variable predicts β only because recipes with more code also have
different number statistics. Code share explains the variation, and nothing is left over for frequency.

---

## 3. The shape of number representations

| Question | Result |
|---|---|
| Do frequent numbers get a different shape? | slightly more spread out at fixed size and digit count, in all 7 models, mainly through vector length |
| Same tokenizer → same geometry? | yes: same tokenizer gives the same late-layer number topology (pre-registered, 9 models) |
| When does the number line form in training? | abruptly, together with the copy skill (pre-registered) |
| Holes (circles, tori)? | none in any model |
| 1-D manifold? | none detectable (pre-registered); distances are digit-additive with periodic residuals |
| Is the log line just digit length? | partly: length jumps explain ~28% (median) of the decade rise; compression also exists inside one length (pre-registered) |
| How are digits coded? | order decays from the leading digit to the units (both families tested) |
| Is compression information loss? | no: the number is still decodable; compression is geometric (exploratory) |

---

## 4. Does code cause less compression?

### 4.1 Matched recipes (pre-registered)

The same DataDecide recipe trained with and without code, at 5 sizes × 3 training seeds.

| Test | Result |
|---|---|
| β(with code) > β(no code) | **12 of 15 pairs, p = 0.018**; 3/3 seeds at both 300M and 1B |
| Without the copy filter (identical prompts for both models) | 14 of 15, p = 0.0005 |
| When during training (150M) | gap 0.08 at step 5000, then ~0.25 from one third of training on |
| α of the two data mixes | α_OLS −1.47 vs −1.57 (moves with code); α_MLE −1.128 vs −1.112 (does not) |

### 4.2 Prompt format

| Format | Gap (with code − without code) |
|---|---|
| copy prompt `a=a,b=b,n=` | +0.23, 14/15 pairs |
| plain-English copy prompt | +0.06, 11/15 (mixed) |
| arrow list | 10/15 (mixed) |
| one number alone, in a code line or a sentence | no gap |
| JSON / CSV | no gap |
| LaTeX | small gap |
| a Python paragraph placed before the prompt | raises no-code β in 9/9 models (≈ +0.1) |

Code-trained models have β ≈ 1 in every format. No-code models are compressed (≈ 0.5) in dense,
comma-separated number lists, and much less so elsewhere. The `=` sign itself is not the cause.

### 4.3 Continued pretraining (pre-registered, 2–3 seeds)

A no-code 300M model is trained for 300M more tokens. In each arm, one third of the tokens is replaced by the arm's data.
Effect = β(arm) − β(control) at the end of training.

| Arm | Effect per seed | Mean | Verdict |
|---|---|---|---|
| code | +0.148, +0.100, +0.109 | **+0.119** | raises β |
| code with random numbers | +0.305, +0.443 | +0.374 | raises β (3×) |
| code without powers of 2 | +0.114, +0.121 | +0.118 | raises β |
| code with renamed identifiers | +0.077, +0.044 | +0.061 | about half |
| text with shuffled numbers | +0.099, +0.076 | +0.088 | raises β |
| text in `name=n` form | +0.009, +0.041 | +0.025 | ≈ none |
| synthetic counting | −0.002, +0.035 | +0.017 | ≈ none |
| math | −0.014, +0.037 | +0.012 | ≈ none |
| arithmetic sentences | +0.009, +0.014 | +0.012 | none |
| text containing code's numbers | −0.048, −0.004 | −0.026 | none |

- The change in α across arms does not track the change in β (ρ = 0.24).
- How surprising the numbers are does not explain it either (ρ = −0.33).
- Code raises β, and the numbers code contains are not what does it.

---

## 5. Which part of code? The joined comma

### 5.1 Layout arms (pre-registered, seeds 0–4)

All arms use the same code. Only whitespace differs.

| Arm | s0 | s1 | s2 | s3 | s4 | Mean |
|---|---|---|---|---|---|---|
| code as is | +0.148 | +0.100 | +0.109 | | | +0.119 |
| minified | +0.095 | +0.090 | +0.164 | | | +0.116 |
| **commas joined** `a,b` | +0.074 | +0.085 | +0.136 | +0.052 | +0.087 | **+0.087** |
| **commas spaced** `a, b` | +0.020 | +0.030 | +0.016 | +0.010 | −0.042 | **+0.007** |
| pretty-printed | +0.025 | +0.042 | +0.044 | | | +0.037 |
| semicolons `a;b` (same number tokens as joined) | +0.032 | −0.012 | −0.035 | +0.013 | +0.013 | +0.002 |

- Joined beats spaced in **5 of 5 seeds**. Per-seed gaps: 0.054, 0.055, 0.120, 0.042, 0.129; mean 0.080.
- Both pre-registered criteria are met (≥ 4/5 seeds and mean ≥ 0.03).
- Over seeds 0–2, spacing removes 82% of the code effect.
- **Token-identity control (pre-registered 2026-12-30).** In this tokenizer `, 15` and `,15` give different number tokens, so spacing also changes which number tokens are trained. The semicolon arm replaces each comma before a number in the joined code with `;`; its number tokens match the joined arm exactly (numbers glued on the left: 709 vs 709 per 1k; numbers after `digits,`: 0 vs 134 per 1k). It has no effect (mean +0.002) and is below the joined arm in 5 of 5 seeds. Verdict: **comma account supported**; the number token alone does not carry the effect.

### 5.2 Fixed-direction β (rules out a PC1 artefact)

β of the copy prompt, read along a direction learned on plain-English prompts:

| Model | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| control | 0.77 | | 0.82 |
| commas spaced | 0.79 | 0.75 | 0.69 |
| pretty-printed | 0.81 | 0.72 | 0.76 |
| code | 0.89 | | 0.95 |
| commas joined | 0.91 | 0.92 | 0.84 |
| minified | 0.92 | 0.88 | 0.97 |

The joined layouts (0.84–0.97) separate cleanly from the spaced layouts and the control (0.69–0.82).

### 5.3 1B (pre-registered, 3 seeds)

β at the end of continued pretraining (effect = arm − control, same seed):

| Seed | control | commas spaced | commas joined | joined − spaced |
|---|---|---|---|---|
| 0 | 0.473 | 0.519 (+0.046) | 0.652 (+0.180) | +0.133 |
| 1 | 0.520 | 0.521 (+0.001) | 0.872 (+0.352) | +0.351 |
| 2 | 0.490 | 0.567 (+0.077) | 0.887 (+0.397) | +0.320 |
| **mean** | 0.494 | +0.041 | **+0.310** | **+0.268 (sd 0.118)** |

- The gap is positive in **3 of 3 seeds**, larger than at 300M (+0.08 averaged over 5 seeds).
- Joined commas move β about 7× as much as the same code with spaced commas.

### 5.4 Dose (pre-registered, 2 seeds)

Share p of commas joined inside the same code:

| p | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| Mean effect | 0.025 | 0.086 | 0.126 | 0.116 | 0.079 |

- Spearman ρ(p, E) = 0.25 over 10 runs, and E(0.75) > E(0.25). Both pre-registered criteria pass.
- The curve is **not monotonic**: most of the effect appears by p = 0.25, and p = 1 is lower than p = 0.5.
- Honest reading: *some* joined commas are needed, but more does not help.

### 5.5 Separator sweep in untrained models (exploratory)

β of the copy prompt with different separators. Lower means more compressed.

| Separator | no-code 300M | no-code 1B | code 300M | code 1B |
|---|---|---|---|---|
| `,` joined | **0.34** | **0.54** | 0.86 | 0.92 |
| ` ,` (space before comma) | 0.43 | 0.69 | 1.03 | 1.23 |
| `x,` (comma after a letter) | 0.50 | 0.76 | 0.92 | 1.20 |
| tab | 0.44 | 0.85 | 0.88 | 1.07 |
| `\|` | 0.55 | 1.01 | 0.78 | 1.11 |
| `, ` (comma + space) | 0.56 | 1.01 | 1.06 | 1.09 |
| space | 0.59 | 0.87 | 0.91 | 0.87 |
| newline | 0.63 | 0.95 | 1.05 | 1.23 |
| `;` | 0.66 | 0.81 | 1.00 | 0.94 |
| plain English | 0.87 | 0.91 | 1.06 | 1.09 |

- In no-code models, the comma right after a digit is the most compressing separator.
- A comma that does not touch a digit is in between.
- Code training lifts every format to about 0.8–1.2.

Context length: a single preceding `digits,` item is enough. With one item, β = 0.30 (no-code 300M) and 0.49 (no-code 1B), about the same as with the full list.

---

## 6. Where in the model?

### 6.1 Weight transplant (2 seeds, 2 donors)

We copied groups of weights from a trained model into the untrained no-code model. The table shows the share of the full transplant's β gain.

| Group copied | code donor, s0 | code donor, s2 | joined-comma donor, s2 |
|---|---|---|---|
| **blocks 0–3** | **97%** | **100%** | **96%** |
| all MLPs | 76% | 92% | 73% |
| all attention | 14% | 7% | 17% |
| blocks 4–15, embeddings | ≈ 0% | ≈ 0% | ≈ 0% |

### 6.2 Activation patching (exploratory)

For one token position at a time, we replaced the hidden state in the comma prompt with the state from the same prompt written with semicolons. The table shows the resulting β.

| Model | None | Whole prompt | Separator, block 0 | Number, block 1 | Number, later blocks |
|---|---|---|---|---|---|
| no-code 300M | 0.54 | 1.10 | **0.88** | **0.79** | ~0.7 to block 8, back to 0.54 at block 9 |
| no-code 1B | 0.55 | 0.86 | **1.05** | **0.83** | 0.73 → 0.61 → 0.56 by block 4 |
| code 300M | 1.01 | 1.02 | 1.14 | 1.14 | ≈ 1.0 |
| code 1B | 1.07 | 1.03 | 0.68 | 1.17 | ≈ 1.05 |

The comma is read at its own position in block 0. By block 1–2 the information has moved into the
queried number's digits, and later blocks carry it to the output. Code-trained models have no gap to close.

---

## 7. Does it generalise?

### 7.1 Public models, 0.1–3B (exploratory)

β of the joined-comma prompt (`eq`) vs the same prompt with a space before the last number (`eq last-sp`):

| Model | eq | eq last-sp | joined more compressed? |
|---|---|---|---|
| GPT-2 medium | 0.45 | 0.57 | yes |
| Pythia-410M | 0.79 | 1.40 | yes |
| Pythia-1.4B | 1.43 | 1.56 | yes |
| Pythia-2.8B | 1.21 | 1.32 | yes |
| OLMo-1B | 1.11 | 1.33 | yes |
| OLMo-2 1B | 1.26 | 1.59 | yes |
| SmolLM2-1.7B | 1.12 | 1.43 | yes |
| Llama-3.2-1B | 1.64 | 2.02 | yes |
| Llama-3.2-3B | 2.33 | 2.35 | yes (barely) |
| Qwen2.5-0.5B | 1.16 | 1.11 | no |
| Qwen2.5-1.5B | 1.36 | 1.27 | no |

**9 of 11.** Qwen is the exception.

### 7.2 Natural pretraining: Pythia checkpoints (exploratory)

| Checkpoint | eq | eq last-sp |
|---|---|---|
| 1.4B @ 1k | 0.19 | 0.24 |
| 1.4B @ 4k | 0.68 | 0.97 |
| 1.4B @ 16k | 0.48 | 0.63 |
| 1.4B @ 32k | 0.41 | 0.79 |
| 1.4B @ 64k | 1.14 | 1.21 |
| 1.4B @ 143k | 1.43 | 1.56 |
| 6.9B @ 4k | 1.12 | 1.54 |
| 6.9B @ 16k | 0.54 | 0.75 |
| 6.9B @ 64k | 1.03 | 1.32 |

- Joined is more compressed at **9 of 9 checkpoints with a stable fit**. The 1.4B @ 100k fit diverged.
- The gate is present from the first checkpoint onward.

### 7.3 Stable measure across 23 models, 0.1–72B (exploratory)

At 7B and above, PC1 β fits give values of 2–5 and some diverge. We therefore read every model along one
fixed direction: a probe for log n trained on plain-English prompts, then applied unchanged to the copy prompt
written with each separator. It transfers well in every model (R² 0.86–0.98), and β stays in 0.67–1.41.

| Model | `,` joined | `, ` comma + space | space before n | `;` |
|---|---|---|---|---|
| DataDecide no-code 300M | **0.74** | 1.20 | 1.18 | 1.22 |
| DataDecide code 300M | **0.92** | 1.04 | 1.09 | 1.10 |
| DataDecide no-code 1B | **0.85** | 1.06 | 1.05 | 0.90 |
| DataDecide code 1B | **0.99** | 1.10 | 1.17 | 1.07 |
| Pythia-410M | 0.70 | 0.95 | 0.90 | 0.68 |
| GPT-2 medium | **0.91** | 1.07 | 1.00 | 1.17 |
| Llama-3.2-1B | **1.07** | 1.17 | 1.11 | 1.41 |
| Pythia-1.4B | **0.92** | 1.13 | 1.16 | 1.07 |
| Qwen2.5-1.5B | 1.03 | 1.06 | 1.09 | 0.95 |
| OLMo-2 1B | **0.85** | 1.09 | 1.14 | 1.08 |
| Llama-3.2-3B | 1.01 | 1.14 | 0.97 | 1.20 |
| Qwen2.5-7B | **0.89** | 0.98 | 1.06 | 0.94 |
| Pythia-6.9B | **0.85** | 1.00 | 0.91 | 0.95 |
| OLMo-2 7B | **1.02** | 1.11 | 1.10 | 1.14 |
| Llama-3.1-8B | 1.27 | 1.08 | 1.02 | 1.14 |
| Gemma-2 9B | **0.87** | 1.00 | 1.05 | 0.99 |
| Pythia-12B | **0.87** | 1.16 | 1.00 | 0.93 |
| OLMo-2 13B | 0.87 | 0.87 | 0.90 | 0.93 |
| Qwen2.5-14B | 0.82 | 0.81 | 0.89 | 0.83 |
| Qwen2.5-32B | **0.77** | 0.79 | 0.86 | 0.83 |
| OLMo-2 32B | 1.10 | 1.01 | 0.99 | 0.78 |
| Qwen2.5-72B | **0.67** | 0.74 | 0.69 | 0.69 |
| Llama-3.1-70B | 1.18 | 1.04 | 0.92 | 1.19 |

Bold: joined is the lowest of the four formats.

Joined more compressed than each spaced format (sign test, two-sided):

| Models | vs comma + space | vs space before n | vs `;` |
|---|---|---|---|
| all 23 | **19/23, p = 0.003** (median +0.11) | **19/23, p = 0.003** | **19/23, p = 0.003** |
| below 7B (11) | **11/11** | 10/11 | 9/11 |
| 7B and above (12) | 8/12, p = 0.39 (median +0.04) | 9/12, p = 0.15 | 10/12, p = 0.04 |

- **Below 7B the gate is clear and consistent on the stable measure.**
- **At 7–72B it weakens.** It is still present in most models: Qwen2.5-7B/32B/72B, Pythia-6.9B/12B, OLMo-2 7B, Gemma-2 9B. But the median difference shrinks from +0.16 (below 7B) to +0.04, and it is not significant against comma + space.
- **Both Llama-3.1 models (8B, 70B) reverse it**, as do OLMo-2 32B and (by 0.01) Qwen2.5-14B.
- PC1 β puts joined lowest in 22/23 models, but PC1 is not trustworthy above ~3B, so we do not lean on it.
- Mistral-7B could not be loaded (tokenizer) and is missing. The models share families and are not independent samples.

---

## 8. Does it change behaviour?

### 8.1 Counting (continue `s, s+1, s+2,` with s+3)

| Model | Joined | Spaced |
|---|---|---|
| DataDecide no-code 300M | 0.898 | 0.905 |
| DataDecide code 300M | **0.972** | 0.952 |
| our control (s0) | 0.878 | 0.895 |
| our code arm (s0) | **0.928** | 0.920 |
| our spaced-comma arm (s2) | 0.893 | 0.897 |
| our joined-comma arm (s2) | **0.937** | 0.908 |
| all public models ≥ 400M | 0.99–1.00 | 0.99–1.00 |
| our 1B arms (control / spaced / joined, 3 seeds each) | 0.958–0.980 | 0.943–0.967 |

- The prompt format barely matters.
- At 300M, training that raises β also improves counting.
- At 1B, counting is near ceiling and **does not differ between arms**, so the large β shift at 1B comes with no measurable counting change. Comparison at 1B is at chance (0.50–0.52) in every arm and is uninformative.
- Matched DataDecide pairs agree: code models count 4-digit numbers better in 9 of 9 pairs.
- At 7B and above, counting is at ceiling.

### 8.2 Comparison (`max(a,b)` vs `max(a, b)`, max and min averaged)

| Model | Joined | Spaced |
|---|---|---|
| Qwen2.5-7B | 0.894 | 0.919 |
| Qwen2.5-14B | 0.850 | 0.901 |
| Qwen2.5-32B | 0.806 | 0.872 |
| Qwen2.5-72B | 0.935 | 0.942 |
| OLMo-2 7B | 0.715 | 0.797 |
| OLMo-2 13B | 0.907 | 0.945 |
| OLMo-2 32B | 0.911 | 0.962 |
| Llama-3.1-8B | 0.771 | 0.843 |
| Pythia-6.9B / 12B, Llama-3.1-70B | 0.52–0.59 | 0.52–0.59 (near chance) |

- In **all 8 models above chance**, the joined format is worse.
- Caveat: the single-direction comparison task has a length bias. Averaging max and min reduces it, but this is not proven to remove it fully.

---

## 9. Summary of verdicts

| Hypothesis | Verdict |
|---|---|
| Number frequency (α) sets compression | **Rejected** (correlational only; vanishes with code controlled; fails out of sample; not causal in training) |
| Rarely-seen count R | **Falsified** out of sample |
| Co-occurrence, usage context, efficient coding | **Not supported** (pre-registered) |
| Code causes less compression | **Supported, causal** (matched recipes + continued pretraining) |
| Joined commas are the main causal feature | **Supported, pre-registered**: 5/5 seeds at 300M, 3/3 seeds at 1B (mean gap +0.27) |
| Smooth dose-response | **Weak**: criteria pass, curve saturates early |
| Effect located in blocks 0–3 (mainly MLPs), read at the comma in block 0 | **Supported** (transplant: 2 seeds, 2 donors; patching: 4 models) |
| Present in public models and natural pretraining | **Supported up to ~3B** (9/11 models; 9/9 Pythia checkpoints) |
| Visible in 7–72B models | **Weak**: on the stable fixed-direction measure, 8/12 vs comma + space (not significant), with a small median effect; reversed in both Llama-3.1 models. Clear in 11/11 models below 7B. |
| Behavioural consequence | **Partly**: β-raising training improves counting in small models; the joined format hurts comparison in 8/8 large models |

---

## 10. Second review (E20, planned, 3 seeds at 300M)

Plan: `experiments/E20_review/PREREG_E20.md`, pushed before any end-of-training result. Data: `results/e20/`.

**Format exposure or the comma (W2).** Δβ vs control at the end of training, mean of seeds 0–2 [range]:

| Trained on | test `a,b` | test `a;b` | test `a, b` |
|---|---|---|---|
| joined commas `f(2,4)` | +0.106 [+0.09, +0.13] | +0.088 [+0.05, +0.11] | +0.148 [+0.14, +0.16] |
| semicolons `f(2;4)` | −0.005 [−0.04, +0.02] | +0.005 [−0.08, +0.07] | +0.074 [−0.00, +0.14] |

Rule: comma account if S (semicolon arm on `a;b`) ≤ 0.04 and S < J (joined arm on `a,b`) in ≥ 2/3 seeds.
S = +0.005, S < J in 3/3 → **comma account supported**. The control reproduces E18 (β on `a,b` 0.37–0.40).

**Prompt dependence across the 25 recipes (W3).** Robust β, recipes with code (7) vs without (18):

| Test prompt | with code | without | Mann–Whitney p | r(code share, β) |
|---|---|---|---|---|
| `a,b` (main) | 0.99 | 0.49 | 8e-6 | 0.91 |
| `a, b` | 1.23 | 0.91 | 0.006 | 0.77 |
| English | 1.13 | 0.95 | 2e-4 | 0.60 |

**Readout checks (W6, W8).**
- Non-numeric controls: |ρ(PC1, band)| for numerals 0.79–0.95, token-count-matched letters 0.55–0.61, equal-length letters ≤ 0.04.
- Probe: a ridge probe for log n fit on the same format, or on a mix of formats, gives β 0.96–1.00 in all four DataDecide models and all nine E20 runs. The prose-fit probe on `a,b` gives 0.74 (no-code 300M) to 0.99 (code 1B), and after training 0.76 (control) vs 0.90 (joined commas).

**Thousands-separator reading (W1), open.**
- Training data: 77% of digit-comma-digit cases in the control data are thousands separators (428 per M tokens). In the joined-comma code it is 26%, with 952 per M list commas.
- P(another digit) after a joined 3-digit number: 0.22 (control) → 0.35 (joined commas), with semicolons at 0.29. Public no-code vs code models: 0.20 vs 0.21 at 300M and 0.26 vs 0.19 at 1B.
- Band positions: joined-comma training shrinks the 2→3-digit step (0.62 → 0.50) and doubles the 3→4-digit step (0.06 → 0.12). Spacing within a length is unchanged.

### 10.1 Where the effect lives: 3-digit numbers (third review, W1; exploratory)

Code: `src/e20_position.py`, data: `results/e20/w1_position.json`, `results/e20/w1_no3digit.json`.
Position = where the 3-digit bands sit on the line between the 2-digit bands (0) and the 4-digit bands (1). It uses layers 5–11 and the median of three prompt seeds. A logarithmic line gives 0.5.

| Model / arm | 3-digit position | Δposition vs control | Δβ, 6 bands | Δβ without 3-digit bands |
|---|---|---|---|---|
| no-code 300M, `a;b` / `a, b` / `a,b` prompt | 0.64 / 0.67 / 0.85 | | | |
| + control text (5 seeds) | 0.81 | 0 | 0 | 0 (β_no3 = 0.84 ± 0.04) |
| + joined commas (5) | 0.73 | −0.083 (5/5 negative) | +0.087 | −0.048 |
| + spaced commas (5) | 0.81 | −0.008 | +0.007 | +0.035 |
| + semicolons (5) | 0.80 | −0.014 | +0.002 | −0.041 |
| + code as found (3) | 0.72 | −0.099 | +0.119 | +0.002 |
| + code, numbers resampled (2) | 0.61 | −0.217 | +0.374 | +0.276 |
| 1B: joined / spaced commas (3) | 0.58 / 0.70 (control 0.73) | −0.156 / −0.028 | +0.309 / +0.042 | +0.013 / −0.015 |
| DataDecide matched pairs | code lowers position in 12/15 (one-sided p = 0.018) | | | |

Reading: the compression differences between layouts and between code and no-code are differences in where a 3-digit number after a comma is placed. This matches a thousands-group reading of `,482` learned from prose (77% of digit-comma-digit cases in the control data are thousands separators). The resample arm is the exception: it also moves the 2-/4-digit bands.

**Recipes and matched pairs without the 3-digit bands (fourth review, W3; post hoc).** Data: `results/e20/w1_recipes.json`, `w1_position.json`.

| Measure | r with code share (25 recipes) | code vs no-code (medians) | Mann–Whitney p |
|---|---|---|---|
| β, all 6 bands | 0.91 | 1.04 vs 0.48 | 8e-6 |
| β without 3-digit bands | 0.62 | 1.15 vs 0.96 | 0.004 |
| 3-digit position | −0.89 | 0.49 vs 0.74 | 8e-6 |

Matched pairs without the 3-digit bands: code higher in 11/15, median gap +0.11, one-sided p = 0.06. The two 150M fits blow up (β ≈ 58), so medians are reported.

Reading: most of the code effect is the 3-digit parsing effect. A smaller whole-line effect of code remains. The layout arms do not produce it, but number content does (resampled numbers: +0.276 without the 3-digit bands).

## 11. Third review (E21, planned; plan `experiments/E21_review/PREREG_E21.md`, pushed before the runs)

**A. Within-file shuffle (300M, seeds 0–2; controls from E18).** Change vs control on the comma prompt:

| Arm | Δβ, 6 bands | Δβ without 3-digit bands | Δ 3-digit position |
|---|---|---|---|
| code as found | +0.119 | +0.002 | −0.099 |
| numbers resampled from all code (seed 2 new) | +0.355 | +0.226 | −0.206 |
| numbers shuffled within each file (new) | +0.436 | +0.150 (seeds +0.20, +0.26, −0.02) | −0.237 |

Rule: S = 0.150 vs R = 0.226, ratio 0.66, between ½ and ¾ → **inconclusive**. Reading: drawing numbers from outside the file is not needed. Breaking the order of a file's own numbers moves β as much.

**B. Prompt-seed intervals (fixed-direction β, 5 prompt seeds, 95% t-interval of the spaced − joined gap).** Data: `results/e21/intervals.json`.
- Space attached to the number (GPT-2-style tokenizers): interval above 0 in **9/9** models.
- Space kept separate (Llama-3, Qwen2.5, OLMo-2, Gemma-2): interval above 0 in **7/11**. It is below 0 in Llama-3.1-8B (−0.17) and OLMo-2 32B (−0.07). Rule (≥ half above 0) → **present** in both groups.
- Deviation: Qwen2.5-14B, Qwen2.5-72B and Llama-3.1-70B did not run because the pod disk filled with model weights.
