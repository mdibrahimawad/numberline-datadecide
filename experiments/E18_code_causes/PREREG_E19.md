# E19 pre-registration: the comma gate and the programming (spacing) arms

Frozen before any E19 result was seen (2026-12-25). Code: `src/beta_fine.FORMATS` (eqsemi, eqlastsp, eqword),
`src/e18_stage_c.py --models e19|e19r`, `src/e18_stage_b.py` arms code_commasp / code_commajoin / code_pretty /
code_minify. One pod, 3×H100, hard budget stop.

## Observation that motivates it (post hoc, from C3/C4)
No-code compression appears in exactly the formats where the query number n directly follows "digits,":
`eq` (…812,4821=) β 0.48 and `colon` 0.52. All other formats give 0.90–0.96 (eqsp, eqnl, csv, latex, json,
prose). `eqnl` has the same number tokens as `eq` (checked with the DataDecide tokenizer), so a leading-space
tokenization account is already ruled out.

## Mechanisms
- **M1 comma-join.** A no-code model reads `812,4821` as one comma-grouped number; the last-token state mixes n with
  the previous context number. Code (`f(2,4)`, `[1,2,3]`) teaches comma lists.
- **M-dense.** Any long run of digits and symbols without spaces gives the compression (the C3/C4 reading).

## G: comma gate (inference; 9 A1 pairs at 300M/750M/1B; then the 25 recipes)
| Format | Prompt | M1 predicts | M-dense predicts |
|---|---|---|---|
| eqsemi | `c1=c1;c2=c2;c3=c3;n=` | no-code ≈ 0.9, gap absent | no-code ≈ 0.5, gap present |
| eqlastsp | `c1=c1,c2=c2,c3=c3, n=` | ≈ 0.9, absent | ≈ 0.5 (still a dense run), present |
| eqword | `c1=c1,c2=c2,c3=c3,x n=` | ≈ 0.9, absent | in between |

Gap present if β(code) − β(no-code) > 0 in ≥ 8/9 pairs; absent if ≤ 6/9 (C3 rule). Median no-code β over the
9 no-code A1 models (25-recipe medians as secondary).
- **M1 supported**: eqsemi and eqlastsp both have no-code median ≥ 0.8 and gap absent.
- **M1 rejected**: both have no-code median ≤ 0.6 (then M-dense stands).
- Otherwise: partial; report as such.

## P: programming arms (Stage B recipe unchanged: no-code 300M, 300M tokens, 1/3 arm; seeds 0, 1)
All four arms are the same starcoder code as arm `code`, with only spacing changed:
code_commasp (`f(2, 4)`), code_commajoin (`f(2,4)`), code_pretty (commas spaced and `a = b`),
code_minify (commas joined and `a=b`). E = β_eq(arm) − β_eq(control), same seed, end of training.
Reference: code E = +0.105 (B2).
- **M1 predicts**: E(commajoin) > E(commasp) in both seeds, and E(minify) − E(pretty) ≈ E(commajoin) − E(commasp)
  (the `=` spacing adds nothing beyond the comma).
- **M-dense predicts**: E(minify) > E(commajoin) and E(pretty) < E(commasp) (both kinds of spacing matter).
- **Neither**: all four within seed noise (0.03) of code. Then layout spacing in training is not the lever.
Layout stats of each arm's data (numbers directly after "digits,", numbers glued on the left, comma-space share)
are logged in `data_<arm>_s<seed>.json`.

## Reruns that save weights
control, code, code_resample, text_shuffle (seed 0), now saving weights at 1/3, 2/3 and 1. Reproduction check:
end-of-training β_eq within 0.03 of B2. Weights are used for exploratory interpretability (attention from the final
`=` to the previous number vs n; patching; component transplant); those analyses are exploratory, not confirmatory.

## Addendum, 2026-12-27, written before any seed-2 run (E19b)
Seeds 0 and 1 gave: M1 supported, M-dense rejected (pretty ≥ commasp in both seeds). Seed 2 tests whether that holds.
Arms: control, code, code_commasp, code_commajoin, code_pretty, code_minify, seed 2, same recipe.
- **Replicates**: E(commajoin) > E(commasp) in seed 2, and the 3-seed mean of E(commajoin) − E(commasp) ≥ 0.03.
- **Fails**: E(commajoin) ≤ E(commasp) in seed 2. Then the M1 result is reported as 2 of 3 seeds.
- M-dense stays rejected unless E(pretty) < E(commasp) − 0.03 in seed 2.
- The share of the code effect removed by spacing, 1 − E(commasp)/E(code), is reported as a 3-seed mean with each seed listed.

Exploratory (not confirmatory) in the same session:
- Cross-family check: the comma gate (eq, eqsemi, eqlastsp, eqword, prose) and the fixed-direction β on non-OLMo
  base models, fixed prompts with no copy filter (`src.e19_mech leak`). Expectation under M1: models whose tokenizer
  splits digits from commas the same way show the same eq < eqlastsp gap; per-digit tokenizers (Qwen) may not.
- Transplant with donors code_s2 and code_commajoin_s2: do blocks 0–3 again carry most of the gain?
- Fixed-direction β on the seed-2 arms.

## Addendum 2, 2026-12-27 17:00 UTC, written before any seed-3/4 or behavioural result (E19c)
Seeds 3 and 4 of control, code_commasp and code_commajoin (300M, same recipe). With seeds 0-2 that gives 5 seeds.
- **Confirmed**: E(commajoin) > E(commasp) in at least 4 of 5 seeds, and the 5-seed mean of E(commajoin) − E(commasp)
  ≥ 0.03. Otherwise reported as k of 5 seeds with the mean.
- If a run does not reach the end of training before the budget stop, its last evaluation (2/3) is reported as such
  and it does not count toward the rule.

Behavioural link (exploratory, `src.e19_behav`): pairwise choice between the larger and smaller number after
`max(a,b)=` vs `max(a, b)=` (and min, and an English prompt), 600 fixed pairs. M1 expects: lower accuracy with the
joined comma in no-code models; the joined-minus-spaced gap shrinks more after commajoin training than after commasp
training.

## Addendum 3, 2026-12-27 18:45 UTC, written before any 1B, dose or ablation result (E19d)
**1B interventions (confirmatory, 1 seed).** Start allenai/DataDecide-dolma1_7-no-code-1B (step69369), same data and
recipe as the 300M seed-0 arms (control, code_commasp, code_commajoin). Prediction: E(commajoin) − E(commasp) > 0.
With one seed this is reported as consistent / not consistent with the 300M result, not as a replication on its own.
**Dose (confirmatory).** Arms code_join25/50/75 (commas spaced, then each joined with probability p), seeds 0 and 1,
300M. With commasp (p=0) and commajoin (p=1) from seeds 0-1: prediction E rises with p; Spearman ρ(p, E) > 0 over the
10 runs, and the mean E at p=0.75 exceeds the mean E at p=0.25.
**Exploratory ablations (no confirmatory claims):**
- separators before n: `,` `, ` `;` `|` tab space newline; comma not touching a digit (` ,n` and `x,n`); 0-3 context pairs.
  M1 expects compression only where a digit is directly followed by `,` and then n.
- residual patching at n's digits / the separator before n, block by block (eq run, eqsemi donor).
- Pythia 1.4B / 6.9B training checkpoints: when the eq < eqlastsp gap appears.
- 30-72B models in bf16.

## Addendum, 2026-12-30, written before any E19f run: token identity vs the comma
Reviewer concern: in the DataDecide (GPT-NeoX) tokenizer `, 15` gives the token `Ġ15` and `,15` gives `15`, so
code_commasp vs code_commajoin also changes which number tokens are trained. New arm **code_semijoin**: the
code_commajoin text with every comma directly before a number replaced by `;` (`f(2,4)` → `f(2;4)`). Its number
tokens are identical to code_commajoin; only the separator differs. Same recipe, seeds 0–4, 300M,
E = β_eq(arm) − β_eq(control), same seed, end of training. References (5 seeds): E(commajoin) = +0.087,
E(commasp) = +0.007.
- **Comma account supported**: mean E(semijoin) ≤ 0.040 and E(semijoin) < E(commajoin) in ≥ 4/5 seeds.
- **Token account supported**: mean E(semijoin) ≥ 0.065 and E(semijoin) < E(commajoin) in ≤ 2/5 seeds.
- Otherwise: partial (both contribute); report the mean with its seed range.
