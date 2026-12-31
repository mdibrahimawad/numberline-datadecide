# What the training experiments identify

This is a retrospective reviewer check. The new analysis uses saved E18–E20 readouts. No new model was trained. It does not depend on the public GPU diagnostic.

**Defensible claim.** Under the tested continuation protocol, changing how commas were spaced in the code stream changed the measured number-line compression on a held-fixed joined test format. The effect was larger on that format than on a prose test. This is a comparison of training policies at a fixed token budget. No intervention here independently randomizes code share, numeric frequency, tokenization and semantics.

## Why the comparison carries causal evidence

In src/e18_stage_b.py the two training arms start from the same model specification per size and use the same nominal windows and shuffling seed within a pair. Training applies comma_join or comma_sp before encoding. It reuses the replay source and matches token budget, learning rate and evaluation procedure. The saved starting β gaps are zero within tolerance. Changing training while keeping the test format fixed distinguishes a training effect from a pure test-time formatting effect. No archived weight hashes or complete data streams establish bitwise identity.

The edit can affect commas outside number lists. Retokenization changes which documents and numerals fit into the token budget. In the first 30M sampled arm tokens the joined arm has 786–1,512 more integer matches per seed despite near-equal fitted slopes. These are consequences of the intervention. They preclude attributing all of the effect to a particular comma token or to semantic grouping. Differential copy acceptance also changes the measured population.

## New paired check against a generic training effect

Run python -m src.acl_validation.training followed by python -m src.acl_validation.specificity from the repo root. Inputs are the trajectory and unfiltered tables, with the upstream hashes in training/inputs.csv. See [paired rows](../../results/acl_validation/training/specificity_pairs.csv) and [summary](../../results/acl_validation/training/specificity.csv). Subtract the spaced-training score from the joined-training score on each test. Within the same training seed subtract the second test effect from the joined-test effect. The comparison against prose changes multiple aspects of the readout. The last-space comparison isolates a text edit but can change tokenization.

| Data and second test | Joined test effect | Second test effect | Difference [95% paired t interval] | Positive pairs |
|---|---:|---:|---:|---:|
| E18 filtered 300M prose | .0801 | .0104 | .0697 [.0408, .0985] | 5/5 |
| E18 filtered 1B prose | .2680 | −.0227 | .2907 [−.0044, .5858] | 3/3 |
| E19 unfiltered 300M prose | .0963 | −.0076 | .1039 [.0190, .1888] | 3/3 |
| E19 unfiltered 300M last comma spaced | .0963 | .0492 | .0472 [−.0427, .1371] | 3/3 |

The filtered 300M interaction starts at zero and averages .0991, .0886 and .0697 at successive checkpoints. This does not establish monotonic growth. E19 reuses three seeds, samples six rather than ten bands, and uses a separate PCA per format. Replaying its generator confirms equal targets and contexts and a single inserted space over 2,700 prompt pairs. It cannot verify the actual historical inputs or the permissive checkpoint loader. E20 also reuses seeds and compares semicolon training instead of spaced training. Its joined-versus-semicolon test interaction is .0285 [−.0005, .0576]. Do not count checkpoints, readouts or reruns as independent trials. Small-sample intervals are descriptive and exploratory. The new contrasts were chosen after seeing existing results.

## Which additional experiments matter?

1. **Highest value for the training claim.** Recover the actual joined and spaced final weights at both sizes. Evaluate identical ten-band initial prompts without resampling, preserve copy outcomes, and use all prompts first. Then report jointly successful prompts separately. Verify strict loading, reproduce the original endpoints before extending, and include prose and final-space comparisons. This closes the main selection gap. Public checkpoints cannot substitute for these arms.
2. **If claiming a particular training token caused the effect.** A new matched training intervention is necessary. Randomize joined versus spaced assignment within matched document pairs using identical replay, starting weights, update counts and seeds. Preselect equal-token-length edit sites with identical numeral strings and verify token IDs and unchanged surrounding sequences. Compare numeric versus nonnumeric comma edits as a negative control. If token identity cannot be preserved, use a separately labelled comma-versus-semicolon substitution with matched token lengths and document hashes. This tests a different treatment. Estimate runtime on a short pilot before committing to training. Never pick seeds until significance.
3. **Public diagnostic.** Paired final-separator changes can test how fixed models respond to prompt edits. The no-code recipe also loses StackExchange. Prefix token counts change sharply at the boundary. A positive diagnostic cannot establish the cause of the training effect, semantic thousands parsing or behavioral mediation. Keep negative results.
4. **Mechanistic and behavioral claims.** Matched directional swaps, sham swaps, common reachable readouts and paired behavior on the same trained models are prerequisites for stronger claims. Defer if weights are absent. Existing patches and 11-model comparisons are descriptive.

## Disposition of all 18 audit issues

| Issues | Evidence and remaining limit |
|---|---|
| 01–03 | Unified fit, scaled layers, coverage and solver checks in geometry. The historical cross-family result changes with protocol. |
| 04–05 | Acceptance, shared slots, E19 unfiltered, outer fit and omission sensitivity in training. Identical ten-band draws remain open. Avoid exclusivity. |
| 06–07 | OLS/MLE, overlap, lineage, StackExchange and StarCoder in evidence. Source attribution remains confounded. |
| 08–11 | E21-B original sign fails, E21-A inconclusive, E20 reused seeds, family dependence and missing models disclosed. No item-level behavior claims. |
| 12–13 | Public prefix experiment pending. Regex events are surface patterns. Verified meaning requires independent evidence. |
| 14–16 | Patch rows archived. Matched causal localization deferred without weights. |
| 17 | Paired training × test contrasts above and E20 matrix. A complete joined/spaced training × joined/spaced test matrix remains unavailable at both sizes. |
| 18 | Versioned code, input manifests, independent fits and tests. Original training streams and custom weight hashes unavailable. |
