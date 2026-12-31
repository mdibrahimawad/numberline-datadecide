# Six retrospective checks for ACL

[Machine-readable results](review.json) · [Reproduction](../../../experiments/acl_validation/FOLLOWUPS.md) · [Paper tables](../../../paper/acl/validated/evidence.pdf)

These checks reuse existing observations. They do not increase the number of independent training seeds.

| Check | Result | Scope |
|---|---|---|
| A1 · Test format | Joined training minus semicolon training at 300M averaged +.111 on joined, +.074 on spaced, +.083 on semicolon and +.011 on prose. | All three E20 seeds were positive on each copy layout. One reversed on prose. Same test format, with selection differences. |
| A2 · Layer and prompt dependence | E18 joined minus spaced training stayed positive across 31 deletions. The mean ranged from .064 to .087 at 300M and .248 to .278 at 1B. | Omit one layer, one prompt seed, or one of each. Keep the primary mean-over-layers then median-over-prompts order. The original 1B 95% interval crosses zero. |
| A3 · Frequency | Adjusting for StarCoder share reduced the joined correlation from .673 to −.030. Adding frequency improved held-out prediction in 1/6 families. | Mean absolute error rose from .143 to .149. Inside the training folds’ two-predictor convex hull, 19 recipes remained and errors were .0915 vs .0921. This cannot exclude other frequency effects. |
| A4 · Patching | Both directions on all four models moved closer to the unperturbed vector after restoring digit states. Both 1B models failed layer-11 calibration. | Use the [hidden-state interpretation](../five/). Do not infer a percentage of numerical meaning mediated. |
| A5 · Coverage | 19/23 for each comparison, 17/23 jointly and 13/19 jointly outside DataDecide. | Five-seed sensitivity on 16 external checkpoints had 11 positive on both averages and 9 positive on both in every seed. The three missing reruns imply 9–12 of 19 under the strict rule. Related families limit inference. |
| A6 · Behavior | Spacing improved accuracy for 11/11 models on maximum, 7/11 on minimum and 9/11 on their average. | Just 6/11 had the expected signs for both geometry and average accuracy. The available aggregate rows cannot establish paired item flips. |

The 300M semicolon-training residual relative to the control averaged +.0021 with a paired 90% interval of [−.0226, +.0269]. A small mean does not establish equivalence. The semicolon manipulation may also affect syntax.

## Input limits

Of 144 E18 cells, 53 differed in retained unique-count totals across arms. For E20 this occurred in 67 of 216 cells. This checks coverage only. Recomputing β on identical original attempts or shared successes requires missing attempted vectors or model weights. The behavior files summarize 600 comparisons with 590 unique pairs. Individual predictions are unavailable for paired resampling.

For A1–A2 see [layer fits](../training/layers.csv), [pairs](../training/pairs.csv) and [acceptance](../training/acceptance.csv). A3 uses [recipes](../evidence/recipes.csv). A4 uses the four [five-study score files](../five/). A5 and A6 use the [public panel](../evidence/public_models.csv), [prompt reruns](../evidence/e21b_prompt_seeds.csv) and [behavior records](../evidence/behavior.csv). Embedded data snapshots in the final analysis bundle preserve the exact versions.

## Earlier checks retained for traceability

- [Contrast calculations](contrasts.txt) cover cross-family and recipe associations, matched coverage and paired β, P3 and outer-band estimates. Recompute from the repository root with `python -m src.acl_validation.contrast_check`.
- [Exploratory diagnostics](exploratory.txt) cover within-width variation, exposure imbalance, alternative decoder training, sign flips and behavior bounds. Run `python -m src.acl_validation.exploratory_checks`. These probes motivated later tests. They do not independently confirm them.
- [Historical replay comparison](historical_comparison.txt) lists directory, table, row count, differing cells and first discrepancy for 39 files. All matched within relative tolerance 1e−5 and absolute tolerance 1e−7 against the previously regenerated tables. This checks the revised outputs and leaves the [earlier solver discrepancy](../../../experiments/acl_validation/README.md) visible.
