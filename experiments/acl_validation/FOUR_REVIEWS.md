# Four reviewer passes on the ACL experiments

Research notes for the authors. Draft references use paper/acl at dd77955. The four passes examine different failure modes of the same results. They are retrospective, with no access to new GPU scores. The pilot only checks loading and speed. No paper edits here.

**Decision.** Retain the causal claim about changing a training policy under fixed-budget continuation. Separate it from the source association, the test-time response and the proposed explanation. The evidence for one does not establish the others. Strongest result to defend is the paired change on the same test format at both scales, followed by the training-by-test interaction. A reviewer can still reasonably dispute claims of a unique mechanism.

## Pass 1 — Could the training result just be correlation?

**Critical objection.** The abstract and experiments.tex lines 40–42 say the 15 pairs differ only in code. The manifests also remove 26 StackExchange files and reweight other sources. All seven recipes with StarCoder include StackExchange and all 18 without StarCoder lack StackExchange. Adding two binary indicators cannot disentangle identical columns. A regression or more test prompts cannot repair this comparison.

**Fix.** Label this a comparison of recipe bundles. Use three separate interventions in the continuation section. Real code versus control is a replacement of a third of the stream (+.119 in β at 300M across three seeds). Joined versus spaced training estimates the effect of the formatting policy (+.080 across five 300M pairs and +.268 across three 1B pairs). Joined versus semicolon training changes the separator before numbers (+.085 at 300M). All use the joined test. Only the second intervention was repeated at 1B among the two separator contrasts. Show the starting checkpoint, replay proportion, paired seed, budget, final endpoint and every arm difference. No extrapolation to training from scratch.

**Second objection.** Does the layout effect simply reflect better models overall? The [paired interaction](../../results/acl_validation/training/specificity.csv) subtracts the prose effect within each seed. It remains positive in 5/5 and 3/3, and 3/3 in overlapping unfiltered runs. The 1B interval includes zero. E20 is a technical rerun with extra prompt cells. Correct “three new seeds” and “every layout” on line 109. No spaced-training arm in E20. The prose readout also changes syntax, endpoint and fitted axis. Use this to qualify generality.

**Strongest missing experiment.** If exact continued-training weights exist, evaluate joined and spaced arms at both sizes on the same unfiltered ten-band draws under both joined and spaced tests. Save all initial copy outcomes. Estimate the training difference on each test and their difference within seed, then repeat on jointly successful prompts. Test all initial draws first to avoid selecting on a consequence of training. Freeze prompt IDs and confirm checkpoint loading against archived endpoints. A collapse on all prompts would narrow the claim to filtered measurements. A reversal between tests would imply context dependence. E19 is partial evidence only. Public base models cannot replace these weights.

**If isolating code itself is essential.** A separately budgeted 2×2 source experiment would independently toggle StarCoder and StackExchange at fixed proportions against the same matched replacement pool. Pair seeds, replay and token counts. Estimate each source effect at both settings of the other, plus the interaction. The result would still concern those replacements. Skip for the narrower layout paper. No new large training campaign is justified by the current deadline.

## Pass 2 — Is the effect an artifact of selection or measurement?

**Major objection.** Comparing means over changing cohorts can create a format effect. The first filtered 60M pair lacks required support. Filtering success also differs sharply between continuation arms. Token budgets are equal, yet the number of integer matches differs. A normalization by the fitted slope does not repair selection.

**New check completed.** Refit the 15 archived alternative conditions and the joined baseline, retaining the same eligible pairs on both sides of each comparison. Require at least one or at least 100 observations per fitted band per prompt seed, and retain bound warnings. A row is a recipe pair, not an independent replication across formats.

| Alternative | Eligible pairs at 100 | Joined gap | Alternative gap | Joined gap larger |
|---|---:|---:|---:|---:|
| Prose | 12 | .257 | .079 | 10/12 |
| Semicolon throughout | 9 | .296 | .128 | 9/9 |
| Only last comma spaced | 9 | .296 | .180 | 6/9 |
| CSV | 9 | .296 | .095 | 7/9 |
| JSON | 9 | .296 | −.020 | 8/9 |
| Colon | 8 | .297 | .246 | 6/8 |

The semicolon attenuation is useful appendix evidence. CSV is mixed (5/9 positive gaps) and one JSON pair has a near-boundary fit. Replace “absent” in line 51 with estimates and coverage. With minimum support one, the arrow mean is −9.425 and median +.088. One pair has a near-boundary fit. At full support the mean is +.068. Report both or omit the arrow interpretation. Do not select the threshold by sign. For prose with minimum one, the matched gaps are .236 vs .045 across 14 eligible pairs.

**New trajectory check.** A2 has one 150M training seed. At steps 5,000 and 10,000 the smallest band counts are 3 and 47. All eight saved gaps are positive, but full support starts only at 23,750 of 38,157 steps. The first observed gap is not an onset estimate. Line 42 should describe this series as descriptive. Show the trajectory with minimum support under each point. Repeated checkpoints do not increase the training sample size.

**Scope.** The 22-model bridge changes several protocol choices together and gives r=.067 on the retained six corpora. Keep the adverse result visible. Use the one primary β. The 300M outer-only change of −.083 has a broad interval. Equivalence to zero has not been established. Neither P3 nor a bend in one projection proves a change in full-state distances. Use the five-PC and omission checks in the appendix.

## Pass 3 — Does a separator effect establish thousands parsing?

**Critical objection.** A copied three-digit string can be treated differently because of token segmentation, positions, familiar syntax or magnitude. Even the new position-matched design changes a demonstration. The current public models differ in their source bundles. No favorable public result could show that parsing mediates the experimental continuation effect. Do not say “entire code effect” in the abstract, line 131 or conclusion.

**Primary GPU test already specified.** Follow [PARSING.md](PARSING.md) with both size pairs, fixed probes, both panels and all widths. Report the primary matched B contrast, D values, signed components, transfer diagnostics and conditional intervals even if unfavorable. A null or opposite result weakens the boundary account. A positive result supports contextual sensitivity. The pilot does not test this prediction.

**Additional diagnostic prepared before seeing scores.** Of 250 ordinary contexts, only 29 have equal prefix token counts at widths 3 and 4 (6, 3, 5, 5, 10 by seed). They retain identical earlier demonstrations and aligned separator and endpoint positions. Compare J(3) without versus with the dedicated source within that subset and its complement. This is the central jump T, not the full four-width B. Use the ordinary panel only. Report every seed with its denominator. Shrinkage confined to equal-count rows would make segmentation more plausible. Persistence would weaken a pure count explanation. Prefix identity and magnitude still change and the tiny subset is selected. Do not use it as a replacement endpoint. No extra inference is needed.

**Only if semantics is central.** Use identical endings for a quantity cue and an item-list cue. Validate cue comprehension independently on unambiguous items, match positions and numeral IDs, counterbalance templates and hold out templates before inspecting geometry. A failed comprehension control makes the experiment uninterpretable. The sharper training control would compare numeric and nonnumeric separator edits in length-matched streams. Neither is needed to report the policy effect. Regex-shaped events, including f(2,482), cannot provide semantic labels.

## Pass 4 — Would the conclusions survive a hostile replication?

**Major objection.** The dose curve has two seeds and is nonmonotonic. The 82% statistic on line 100 is one minus a ratio of three-seed means, with control subtracted from both. It is 81.6% and ranges 78.0–86.0% on deleting one seed. It is neither a mediation fraction nor the five-seed joined-versus-spaced contrast. Report absolute differences first. Display chronological seed additions. Do not multiply evidence across arms sharing a control. A two-sided exact sign test gives .0625 at 5/5 and .25 at 3/3 under independent symmetric signs. Neither ratio supports population certainty.

**Generalization.** E21-B fails the written direction (2/11 separate-token positive intervals). Reversing gives 7/11. Distinguish these on line 151. The family majority rule drops the Llama tie, while a family median makes Llama negative (−.0143). Hence “all families” depends on aggregation. Report 19/23 directions, family medians, missing runs, and 9/11 behavioral improvements without selecting models by performance on the same task. Include same-digit-length results and reversed models. The prose probe is refitted by seed. Behavior, early-block patching and geometry are separate observations. A patch beyond the readout cannot affect it. Avoid a circuit ranking and behavioral mediation unless the matched patch controls in CAUSAL_AUDIT.md can be run.

**Figure checks.** Put training interventions and test prompts on different axes. Mark missing cells explicitly. Show each paired seed and a zero line, with the two scales separate. Label the recipe contrast “full minus no-code recipe” and disclose StackExchange in the caption. For the mechanism, plot all four prefix widths and token-count distributions alongside the primary contrast. Show the contrary outer-only estimate adjacent to the main β result.

## Execution order

1. **No GPU required, completed.** Common-support format table, A2 trajectory, training interactions, endpoint checks and analysis of the frozen input overlap. Reproduce the new tables with python -m src.acl_validation.reviewer from the repository root. See [formats](../../results/acl_validation/reviewer/formats.csv), [pairs](../../results/acl_validation/reviewer/pairs.csv), [trajectory](../../results/acl_validation/reviewer/trajectory.csv).
2. **Existing pod.** After a successful pilot, use the existing full command. Do not modify the frozen experiment or rent additional devices. Download and verify the result archive. After extraction, run python -m src.acl_validation.prefix_check FROZEN_INPUT_DIRECTORY EXTRACTED_RESULTS_DIRECTORY where the first directory contains inputs.jsonl.gz and the second contains the score archives and full JSON files. This writes prefix_sensitivity.csv locally. Model effects remain unknown until results arrive.
3. **If trained weights are recovered.** Prioritize the paired unfiltered matrix in pass 1. Otherwise record this limitation. Do not retrain simply to recover missing artifacts without a budgeted decision.
4. **Only for stronger claims.** Independent source factorial, token-matched retraining, validated semantic cues and matched behavioral interventions. These answer distinct questions. More public models or more prompt seeds cannot replace controlled training.
