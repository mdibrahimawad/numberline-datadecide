# ACL experiment validation

[Current experiment record](../../paper/acl/validated/evidence.pdf) · [Claim guide](../../README.md) · [RunPod results](../../results/acl_validation/runpod/) · [Semantic protocol](SEMANTIC.md) · [Verified results and failed controls](../../results/acl_validation/semantic/) · [Source protocol](SOURCE.md). Earlier reviewer notes record the state before GPU results arrived.

This is a retrospective analysis of [3863aba](https://github.com/mdibrahimawad/numberline-datadecide/tree/3863abada567243a9923b644dc7e435c16809461). It leaves the original experiments and manuscript intact. Use the [validation tables](../../results/acl_validation) for corrected numbers. The analysis starts from stored scores, counts and model summaries. It does not independently reproduce pretraining, raw data extraction or model inference.

For the newer runs, see the [follow-up results and verification guide](FOLLOWUPS.md), including every failed control and the layer-specific correction.

## Which claim is supported?

**Changing comma spacing in the code used for continued pretraining changed the measured number line.** With the joined test prompt held fixed, joined training raised β and lowered the relative three-digit position P3 in every joined-versus-spaced training pair at both scales. Higher β means less compression under this readout. The controlled comparison is stronger than the cross-recipe association.

| Training difference on joined test | Pairs | Mean Δβ [paired 95% t interval] | ΔP3 | Δβ omitting three digits | ΔP3 beyond outer fit |
|---|---:|---:|---:|---:|---:|
| 300M joined − spaced | 5 | +.080 [.029, .131] | −.076 | −.083 | −.090 |
| 300M joined − semicolon | 5 | +.085 [.018, .152] | −.069 | −.007 | −.059 |
| 1B joined − spaced | 3 | +.268 [−.024, .560] | −.127 | +.029 | −.120 |

Use [summary](../../results/acl_validation/training/summary.csv) and [individual differences](../../results/acl_validation/training/pairs.csv). The unit is a paired training seed. The t intervals assume independent, approximately normal paired differences. Few seeds, shared replay, overlapping data and repeated scales limit interpretation. The 1B interval includes zero. Under a symmetric sign null, even five of five yields two-sided p=.0625. Do not pool sizes, prompt seeds or layers as independent trials. All quoted endpoint contrasts start at equal saved β, consume 299,892,736 tokens per run and use peak learning rate .0003. Equal metrics cannot verify weight identity.

## Measurement and stress tests

Use one primary β. Set x = log10(n) − 1 and fit PC1 = a + s β^x by least squares on bands 1,2,4,5,7,8, using the linear-in-x limit at β=1. PC1 is inherited from the ten-band archive. Average β over layers round(5L/16) through round(11L/16), embedding at zero, nearest even on ties. Take the median over prompt seeds 45–47. P3 = ((m4+m5)/2 − m1)/(m8−m1) for PC1 band means m. E19 fixed probes and single-layer patches have different estimands. See the [geometry definitions](../../results/acl_validation/geometry/README.md).

* **Selection.** The pooled accepted/tried rates for joined versus spaced training are 97.48% vs 84.26% at 300M and 99.96% vs 99.34% at 1B. These include retries. Matching archived slots and targets gives Δβ +.097 and +.269. Contexts can differ, and the PC axes were fitted before matching. E19 unfiltered 300M gives +.096 on PC1 and +.149 on a prose-trained direction, on three overlapping seeds with six-band PCA and different sampling. This reduces concern about selection but cannot recover identical initial ten-band draws.
* **Projection.** The 300M five-PC extreme-anchor projection moves −.029 [−.059, .002]. Its distance ratio moves −.006 with mixed signs. Limit the claim to movement on the measured axis. The outer-only fit retains the original PC1. Its predicted P3 uses observed targets. The negative excess survives every single outer-band omission on average. Omitting band 8 causes five near-boundary fits across the 300M joined/spaced comparison and some seed reversals. The 300M outer-only Δβ interval [−.233,.068] leaves substantial effects possible. Avoid exclusivity and mediation claims.
* **Source confounding.** The [mixture comparison](../../results/acl_validation/evidence/matched_sources.csv) shows that the no-code recipe drops 93 StarCoder files and 26 StackExchange files. Both sources occur in the same seven of 25 recipes and neither appears in the other 18. Remaining sources are reweighted. Binary exposure cannot distinguish them. Dedicated share measures a source, not every snippet of code.
* **Matched coverage.** One filtered 60M default no-code prompt seed lacks group 5. Requiring all six bands gives 12/14 higher β and 11/14 lower P3 with the full recipe. Requiring 100 per band gives 10/12 on each. Unfiltered gives 14/15 on each. See [coverage rules and common pairs](../../results/acl_validation/geometry/paired_summary.csv). Different denominator rules answer different questions.
* **Format and token identity.** The spacing edit applies outside numeric lists too. Training token budgets can change which text is seen. The five-seed mean glued counts per thousand are 663.83 joined and 663.81 semicolon. Similar rates cannot demonstrate identical tokens. The joined arm versus control raises next-digit probability after three joined digits at 300M in E20, while the public 1B full recipe has a lower probability than its no-code counterpart. A regex also treats f(2,482) as a thousands-like string. The E20 event samples cover only seed 0 and include replay.

## Frequency and external evidence

α is the signed log–log OLS slope for positive counts over integers 1–10,000. The underlying reconstructed count stream is approximately 100B tokens per recipe. β uses the 1B default checkpoints. The [full association table](../../results/acl_validation/evidence/associations.csv) includes density, math and subgroup checks.

| Test prompt | r(OLS α, β) | r(MLE α, β) | r(StarCoder share, β) | partial r(OLS α, β given share) |
|---|---:|---:|---:|---:|
| Spaced | .620 | −.097 | .771 | .104 |
| Joined | .673 | −.187 | .913 | −.030 |
| Prose | .351 | .004 | .601 | −.183 |

Estimator choice matters. Linear adjustment attenuates the association and cannot rule out other frequency effects. The original six-corpus inclusion set gives r=.067 under the joined six-band reanalysis. Prompt, layer aggregation and estimator changed together. Preserve this adverse sensitivity separately. Do not transfer the earlier correlation to the current definition.

* **E20.** The [original rule](../E20_review/PREREG_E20.md) favors the comma account within this design (J=.1062, S=.0053). The separate joined-versus-semi training interaction on joined versus semi tests gives +.0413, +.0182, +.0261 in β. The spaced-minus-joined test gap grows from .184 in control to .226 under joined training. There was no spaced-training arm in E20. The plan was written during runs. Seed labels overlap E18.
* **E21-A.** S=.1495, R=.2264. The [planned predictability test](../E21_review/PREREG_E21.md) is inconclusive. E18 controls supply all three seeds and E18 supplies the first two resample runs. The sampled mixture α shifts for resampled code and code-number text on seeds 0–1 are +.066 and +.070. The replacement-arm shifts are +.315 and +.322.
* **E21-B.** The literal joined-minus-spaced criterion fails with 2/11 separate-token models above zero. Even three additional positives would give 5/14. Reversing the sign gives 7/11 and 9/9 attached, descriptive only. The first three of five prompt seeds overlap earlier analyses. Each seed refits its prose probe and keeps it fixed across formats. The earlier 23-model prose-axis results give 19/23 positive spaced-minus-joined differences. The comparison task improves on average for 9/11 models, mean +3.82 percentage points. Of 600 pairs, 590 are unique and 147 match digit length. Model families repeat. Aggregate scores cannot establish behavioral mediation.
* **Mechanism.** Inspect all four patch baselines and donors before interpreting differences. Small donor gaps make normalized recovery unstable. Readout at layer 11 excludes downstream blocks by construction. Strong circuit claims and matched-prompt reruns need the original continued-training weights. The [public-checkpoint diagnostic](PARSING.md) and [equal-token control](EXTRA_CONTROLS.md) are complete. See [verified results](../../results/acl_validation/runpod/) for matched and ordinary estimates, calibration failures and the limits on interpretation.

## Reproduce

Run from the repository root, with ordinary Python assertions enabled. Tested with Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. The budget test runs without a cloud SDK. The three CPU commands write separate directories and can run concurrently. Reruns replace only the derived tables.

~~~sh
python -m src.acl_validation.geometry
python -m src.acl_validation.evidence
python -m src.acl_validation.training
python -m unittest discover -s tests -p 'test_acl*.py'
~~~

The output tests reconcile the two independent 75-cell recipe tables, verify archived input hashes and compare 5,445 six-band layer fits to the original solver. They use the checked-in outputs, so run the three commands first to test regeneration. For archive provenance use geometry model-table hashes, evidence/provenance.json and training/inputs.csv.

| Directory | Tables to inspect |
|---|---|
| [geometry](../../results/acl_validation/geometry) | recipes, matched_models, pairs and paired_summary for coverage, corpus_summary and cross_family for the 22-model bridge, layers and counts for individual fits |
| [evidence](../../results/acl_validation/evidence) | recipes, mixtures, matched_sources, associations and exclusions for α and share, public_models, e21b tables, behavior and family_summary for external checks |
| [training](../../results/acl_validation/training) | trajectory and exposure for saved metadata, endpoints and layers for recalculation, pairs and summary for contrasts, slots, acceptance, unfiltered and leave_band for selection and sensitivity, rules and interaction for E20/E21, probe, patch, next_token, controls and regex for exploratory checks |

Training endpoints are recomputed from archived PCs. Trajectories at other times and E19/E20 auxiliary checks use archived summaries. Empty fields indicate unavailable or inapplicable data. All results here are retrospective unless a linked original plan says otherwise.


## Independent audit corrections

A grid search exposed competing minima that a single bounded search missed. The corrected solver compares separated interior peaks and endpoints. Of 5,445 six-band layer fits, one changed materially (StarCoderBase 7B, seed 45, layer 28). A dense independent scan favors log β of −6 over +6. The model median and all headline six-band comparisons are unchanged. The outer-only sensitivity for RedPajama INCITE Base 3B and six leave-band rows changed. Omitting band 8 now gives mean excess difference −.1166 for 300M joined versus spaced. Keep the individual reversal visible.

The two filtered 1B default recipe archives repeat the matched analysis arrays. Their per-band attempt counts can be found under the same recipe names in geometry/counts.csv. Do not count them twice. All nine shared E18/E20 arm and seed combinations have matching sampled data statistics. Treat E20 as a technical rerun with additional prompts.

See [causal audit and new paired prompt comparisons](CAUSAL_AUDIT.md) for the scope of the training claim.
