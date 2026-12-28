# E18 Stage A results (A1–A4), run on a RunPod A100, 2026-12-20

Pre-registrations: `PREREG_A1_A2.md` (frozen 86549fc), `PREREG_A3_A4.md` (frozen 98bf22f).
Data: `results/e18/report.json` (A1, A2, α), `results/e18/a34_report.json`, `results/e18/a34/*.json`,
pod logs `results/e18/pod_logs/`.

## A1: does removing code lower robust β? **REPLICATES**
Δ = β(dolma1_7) − β(dolma1_7-no-code), same size, same training seed, latest common step.

| size | Δ per training seed | mean | 3/3 positive? |
|---|---|---|---|
| 60M | −0.16, +0.16, +0.07 | +0.02 | no |
| 150M | +0.29, −0.02, +0.15 | +0.14 | no |
| 300M | +0.49, +0.52, +0.27 | +0.43 | **yes** |
| 750M | +0.08, −0.06, +0.29 | +0.10 | no |
| 1B | +0.36, +0.31, +0.40 | +0.36 | **yes** |

Sign test: 12/15 positive, one-sided p = 0.018 → passes the pre-registered bar (≥ 12/15).
Smallest size that replicates in 3/3 seeds: **300M** (where Stage B can train from scratch).
Caveat: at 60M, and early in training at 150M, the no-code models often fail the copy filter (~540 of 1000
prompts kept after ~65k tries), so the long-number bands are thin and those β values are noisy.

α of the two recipes (exact 100B counts, seed 2): α_OLS dolma1_7 −1.47 vs no-code −1.57 (Δ +0.10);
α_MLE −1.128 vs −1.112 (Δ −0.016). The line-fit α moves with code; MLE α does not.

## A2: when does the gap appear? (150M, default seed, descriptive)
| step | 5000 | 10000 | 13750 | 18750 | 23750 | 28750 | 33750 | 38157 |
|---|---|---|---|---|---|---|---|---|
| β dolma1_7 | 0.33 | 0.34 | 0.46 | 0.44 | 0.53 | 0.50 | 0.56 | 0.57 |
| β no-code | 0.25 | 0.29 | 0.23 | 0.25 | 0.23 | 0.23 | 0.31 | 0.27 |
| Δ | 0.08 | 0.05 | 0.24 | 0.19 | 0.30 | 0.27 | 0.25 | 0.29 |

The hunch holds: a small gap exists early, it opens by about 1/3 of training and then stays.
The code model keeps moving away from compression; the no-code model stays flat at about 0.25.

## A3: is the effect general or tied to code context? **Neither (effect absent outside the copy prompt)**
With one number shown alone (4 code lines, 4 sentences, no copying), both models give β ≈ 1.6–2.0
(near-linear) and the code model is *not* higher:
Δ_code-context = −0.10, −0.28, +0.06; Δ_text-context = −0.09, −0.20, +0.11 (3 training seeds).
General change: 1/3 → not supported. Stronger in code context: Δ_code − Δ_text > 0 in 0/3 → not supported.

**Main implication:** the code/no-code β gap is found with the standard β prompt (`a=a,b=b,c=c,n=` copy
list), not when a number is read alone. The standard prompt itself looks like code (assignments, commas).
So the measured effect may be "code training changes how the model represents numbers *in list/assignment
prompts*", not a change of the number line in general. This must be resolved before Stage B
(next test: the copy prompt rewritten in plain text, e.g. "a is a, b is b, …").

## A4: does behaviour follow β? **Not supported, test uninformative**
Few-shot "Which is larger" accuracy is near chance for all 1B models (e.g. dolma1_7 default: 42% 2-digit,
53% 3-digit, 57% 4-digit). Code minus no-code 4-digit accuracy: +0.06, −0.08, +0.04 (2/3, primary fails).
Across the 25 recipes: Spearman(β, 4-digit accuracy) = 0.05 (secondary fails); with α_OLS 0.15, α_MLE 0.18.
1B models cannot do this task, so it says nothing about β either way.
