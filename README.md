# ACL 2027 · What shapes the number line in language models?

**Work from `acl-2027-final` for all experiments, analysis and drafting.** This branch contains the studies from all six GitHub branch tips checked at consolidation. Start with the [five-page experiment record](paper/acl/validated/evidence.pdf). It includes the original figures, follow-up tables and interpretation limits. See the [complete follow-up index and CPU verification instructions](experiments/acl_validation/FOLLOWUPS.md).

| I need to… | Open |
|---|---|
| Find the correct experiment for a paper section | [Claim and experiment guide](#claim-and-experiment-guide) |
| Check the measurement definitions or reviewer concerns | [Validation methods](experiments/acl_validation/README.md) · [causal audit](experiments/acl_validation/CAUSAL_AUDIT.md) |
| Copy a table or figure into LaTeX | [Generated figures, rows and values](paper/acl/validated/) · [rebuild instructions](paper/acl/validated/README.md) |
| Revise the manuscript | [Draft and revision checklist](paper/acl/README.md) · [LaTeX](paper/acl/main.tex) |
| Find an older experiment or a conflicting result | [Study index](experiments/README.md) · [branch inventory](archive/branch-variants/README.md) |

## Claim and experiment guide

| Paper question | Current evidence | Use in the draft |
|---|---|---|
| Is frequency associated with compression across families? | [Cross-family results](results/acl_validation/geometry/corpus_summary.csv) · [model estimates](results/acl_validation/geometry/cross_family.csv) | The original six-corpus inclusion set gives a weak joined-prompt association under the current measure. Keep earlier estimates separate. |
| What changes across 25 recipes? | [Associations](results/acl_validation/evidence/associations.csv) · [per recipe](results/acl_validation/evidence/recipes.csv) · [sources](results/acl_validation/evidence/matched_sources.csv) | Adjusting for StarCoder share weakens the association. StarCoder and StackExchange co-occur. |
| Do matched recipes differ? | [E18 coverage](results/acl_validation/geometry/paired_summary.csv) · [model pairs](results/acl_validation/geometry/pairs.csv) | Require six-band support. Use filtered, threshold 1, own. Report the missing pair. |
| Does formatting during training change β? | [E18–E20 paired seeds](results/acl_validation/training/pairs.csv) · [intervals](results/acl_validation/training/summary.csv) · [specificity](results/acl_validation/training/specificity.csv) | Strongest intervention. Compare joined versus spaced training on the same joined test. The 1B β interval includes zero. |
| Does the result survive alternative measurements? | [Copy selection](results/acl_validation/training/acceptance.csv) · [outer bands](results/acl_validation/training/leave_band.csv) · [unfiltered](results/acl_validation/training/unfiltered.csv) | Include sensitivity checks and adverse results. Repeating the identical-prompt analysis on the original trained arms requires missing weights. |
| Does the model respond to a comma boundary? | [Verified RunPod results](results/acl_validation/runpod/) · [design](experiments/acl_validation/PARSING.md) · [token control](experiments/acl_validation/EXTRA_CONTROLS.md) | Both matched contrasts are positive. Ordinary 300M is uncertain. Poor within-length calibration limits the interpretation. |
| Can we localize the mechanism or generalize to behavior? | [Patches](results/acl_validation/training/patch.csv) · [E21 decisions](results/acl_validation/evidence/e21b_verdicts.csv) · [behavior](results/acl_validation/evidence/behavior.csv) | Exploratory. Preserve E21-A's inconclusive outcome and E21-B's failed sign criterion. Avoid causal mediation claims. |
| Does an explicit cue change the reading of a comma? | [Semantic results](results/acl_validation/semantic/) | **Inconclusive.** All four checkpoints failed the comprehension controls. Neither size qualifies for neutral-cue recipe comparisons. |
| Does the preceding digit matter most before three digits? | [Five follow-ups](results/acl_validation/five/) | The predicted peak failed at both sizes. Layer-11 calibration limits the patch interpretation at 1B. |
| Does the model use the concatenated value? | [Ten tasks and free generation](results/acl_validation/ten/) | Counting preferences shifted with spacing, yet the suffix remained dominant. No repeated semantic claim passed. |
| How stable are the training and behavior claims? | [Six retrospective checks](results/acl_validation/audits/) | Separate the 17/23 joint geometry count from the 19/23 marginal counts. Report all 11 behavior models. |
| Can StarCoder be separated from StackExchange? | [Four-arm HPC test](experiments/acl_validation/SOURCE.md) · [sampling](experiments/acl_validation/SOURCE_DATA.md) | [20 runs verified](results/acl_validation/sources/). The primary difference in β was +.02585 [−.01190, .06360]. Source attribution remains inconclusive. |
| Do geometry edits shift copying toward higher numbers? | [Problem 3](results/acl_validation/next/) | Geometry moved at all four checkpoints. The predicted direction failed at all four. |
| Does restoring early suffix states recover counting preferences? | [Problem 4](results/acl_validation/next/) | Three checkpoints passed. The 1B code exception prevents a four-checkpoint replication claim. |
| Does spacing transfer to max/min comparisons? | [Problem 6](results/acl_validation/next/) | None of 16 strata met the plain competence rule. The formatting effect remains unestimated. |

## One measurement convention

- **α** is the signed OLS slope of log count on log integer for positive counts from 1 through 10,000. MLE is a sensitivity check.
- **β** uses the continuous six-band fit on the ten-band PC1 axis at the final prompt token. Average layers from rounded 5L/16 through rounded 11L/16, then take the median across prompt seeds 45–47. Higher β means less compression. The paper uses the correct-copy filter. Label unfiltered checks explicitly. No best-layer selection or geometric mean in the primary analysis.
- **Prompt** depends on the comparison. Report spaced, joined and prose recipe estimates separately. For the main training intervention keep the joined test fixed. **P3** measures relative placement of three-digit targets. **B and T** measure probe contrasts on fixed public checkpoints. Neither is β.
- The [derived results](results/acl_validation/) supply paper estimates. The [experiment history](experiments/README.md), [original summaries](RESULTS.md) and [plans](experiments/PLANS_AND_DEVIATIONS.md) preserve earlier analyses and decisions. Historical protocols retain their original labels.

## Adding results

Keep new protocols under `experiments/acl_validation/`, analysis under `src/acl_validation/`, and verified outputs under `results/acl_validation/<study>/`. Store the design, seeds, raw scores, checksums and environment with each study. Update the guide and regenerate the paper files together. Do not count reused prompts or checkpoints as independent training runs. Keep model weights and raw training corpora in durable storage outside Git.

This research branch contains identifiable project history. Prepare a separate anonymous submission package when the manuscript is ready.
