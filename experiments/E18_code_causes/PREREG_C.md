# E18 Stage C: is the code effect tied to the code-like copy prompt? Pre-registration

Status: **frozen before any Stage C model was measured** (the commit that adds this file).
Code: `src/e18_stage_c.py` (prompt formats in `src/beta_fine.FORMATS`). Plan: [`PLAN.md`](PLAN.md).

## Why
Stage A1 showed that removing code lowers robust β (12/15 matched pairs, p = 0.018). A3 found no gap when a
number is read alone in a code line or a sentence. The standard β prompt `c1=c1,c2=c2,c3=c3,n=` looks like
code. Two alternative explanations must be ruled out before training experiments (Stage B):
1. **Prompt format:** the gap exists only for code-looking prompts.
2. **Prompt selection:** the copy filter keeps different prompts for different models (the small no-code
   models copy badly), so the two models of a pair are measured on different prompt sets.

## Measurements (all else = the standard protocol)
Robust β: 10 bands × 100 prompts × prompt seeds 45–47; inside-length bands 1,2,4,5,7,8; `fit_continuous`
on PC1; mean over layers round(5L/16)..round(11L/16); median over prompt seeds.

| Condition | Prompt | Copy filter |
|---|---|---|
| `prose` | `c1 is c1. c2 is c2. c3 is c3. n is` | on |
| `arrow` | `c1 -> c1⏎c2 -> c2⏎c3 -> c3⏎n ->` | on |
| `eqnf` | `c1=c1,c2=c2,c3=c3,n=` (standard) | **off**: the same 1000 prompts per seed for every model |

Models: the 30 A1 models (dolma1_7 and dolma1_7-no-code; 60M, 150M, 300M, 750M, 1B; 3 training seeds;
latest common step) and the 25 DataDecide 1B recipes (seed default, step 69369).

## Predictions and tests
Δ = β(dolma1_7) − β(no-code) per matched pair (15 pairs).
- **C1 primary (prose):** Δ_prose > 0 in ≥ 12 of 15 pairs (one-sided sign test, p < 0.05).
  - **GENERAL** if it passes: the code effect does not need a code-looking prompt.
  - **FORMAT-BOUND** if ≤ 8 of 15 are positive.
  - **MIXED** otherwise.
- **C1 secondary (arrow):** the same test and verdict words, reported.
- **C2 (eqnf):** Δ_eqnf > 0 in ≥ 12 of 15 pairs. If it passes, the A1 gap is not caused by prompt
  selection. If ≤ 8 of 15, the A1 result is attributed to selection and the code story is reopened.
- **Size of the effect (descriptive):** the median over pairs of Δ_condition / Δ_standard.
- **25 recipes (secondary):** r(code share, log10 β_prose) > 0.5, and r(log10 β_standard, log10 β_prose) is
  reported over all 25 and within the 18 zero-code recipes.
- **α in parallel:** r(α_OLS, log10 β_condition) and r(α_MLE, log10 β_condition) over the 25 recipes and
  within the 18 zero-code recipes, reported for every condition.

## Consequences for Stage B
- If the prose result is GENERAL, Stage B evaluates both `eq` and `prose` β, with `eq` primary.
- If it is FORMAT-BOUND, Stage B keeps both, but the paper claim narrows to "code changes how numbers are
  represented in list / assignment contexts". Arm effects are then judged on `eq` and `prose` separately.
