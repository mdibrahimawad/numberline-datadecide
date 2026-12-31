# RunPod results for the ACL submission

Both archives were read successfully. All 40 arrays contain finite scores for seven layers. Frozen input hashes match, main score hashes match and the stored predictions reproduce the reported seed contrasts. This checks the analysis starting from saved predictions. No weights were rerun.

## Main test

The prose-trained probe estimates log magnitude. D measures how much a comma versus a semicolon shifts the estimate for three-digit targets relative to two- and four-digit targets. J(k) compares D after k versus k+1 preceding digits. B compares J(3) with the average of J(2) and J(4). All differences below subtract the full recipe from the recipe without dedicated code. B is a diagnostic, distinct from compression β.

| Matched panel | 300M primary | 1B follow-up |
|---|---:|---:|
| B without dedicated code | .0780 | .1002 |
| B full recipe | .0327 | .0546 |
| Difference [95% interval] | .0453 [.0040, .0866] | .0456 [.0010, .0902] |
| Positive pairs | 5/5 | 5/5 |
| J(3) difference, T | .0257 | .0485 |
| Weighted two, three, four digit contributions to T | −.0125, +.0596, −.0215 | −.0469, +.1170, −.0216 |
| J(2), J(4) differences | −.0590, +.0197 | −.0245, +.0302 |
| Ordinary panel B difference | .0383 [−.0069, .0835] | .0528 [.0081, .0975] |

Both matched tests satisfy the numerical rules. The three-digit contribution dominates and every leave-one-out mean remains positive. Both recipes show a response. The full recipe shows a smaller one. The ordinary 300M result is uncertain, and its matched J(2) difference is larger in absolute value than J(3). Avoid claiming a unique discontinuity.

## Follow-up control

This tests T, a different contrast from B. With equal prefix token counts and fixed earlier context, T is .0571 [.0387, .0755] at 300M and .0467 [.0329, .0605] at 1B. The corresponding changing-token results are .0373 [.0060, .0685] and .0303 [.0095, .0512]. Equal minus changing is .0198 [−.0013, .0409] and .0163 [.0038, .0289]. The small equal-count subset of the original ordinary panel (29/250 contexts) is directionally consistent. Token count alone is an unlikely explanation in these samples. Token identity and numeral frequency remain possible explanations.

## Scope

Prose validation predictive R² exceeds .996 on average in each model. Matched joined-prompt R² ranges from .595 to .826 overall, but three-digit R² ranges from −6.38 to −1.31. Within that group a constant group mean predicts better. The probe captures relative shifts and is unreliable for absolute magnitude here. True values cancel within separator pairs. An exploratory division by each model's pooled transfer slope preserves both positive matched differences but cannot correct arbitrary calibration errors.

Intervals are approximate paired t intervals over five prompt/probe seeds on fixed checkpoints. They do not measure training-run uncertainty. Use this as supporting evidence for context sensitivity. It does not establish semantic understanding, mediation through β, or a separate causal effect of StarCoder versus StackExchange.

## Recompute from the repository root

```sh
d=results/acl_validation/runpod
python -m src.acl_validation.prefix_check "$d/frozen" "$d/frozen"
python -m src.acl_validation.verify_runpod
```

The two subdirectories include the GPU outputs and the frozen input designs. The independent calculation in [verified.txt](verified.txt) prints mean and 95% interval as three numbers. Rescaling is an exploratory sensitivity only.
