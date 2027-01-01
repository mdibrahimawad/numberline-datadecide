# P4 • Does an early digit pathway change counting preferences?

## What the older experiment measured

The archived five-study job (`ACL-five-runpod.tar.gz`, `inference.py` lines 43–88) switched the first block's separator residual and restored the second block's digit residuals. The earlier sham restored a token **before** the separator. Causal masking makes it unchanged, so this is a useful software check but cannot establish specificity against an equally large perturbation. The donor indexing, hook order, direction coding and equals-sign extraction look consistent with the original design.

The readout matters. In `analysis.py` lines 291–302 the calibration check averages seven predictions, while patch scores use the final decoder alone. The historical bidirectional flag at line 333 does not require the layer-specific gate. Replaying `ACL-ten-runpod.tar.gz`'s `audit/audit_patch.py` against the original `acl-five-results.tar.gz` verified the following R² values for the actual layer 11 readout, with 100 explicit-field observations per cell. This reproduces a correction already in the repository.

| Checkpoint | Comma 1 | Comma 9 | Semicolon 1 | Semicolon 9 |
|---|---:|---:|---:|---:|
| 300M reduced | .8764 | .8328 | .8649 | .8760 |
| 300M full | .6631 | .7522 | .6492 | .7823 |
| 1B reduced | −1.3753 | −.8460 | −1.7708 | −.9168 |
| 1B full | .0592 | .2373 | −.1384 | −.1209 |

Both 1B calibrations fail. Restoring digit states reduced mean distance to the original state in all eight model-direction cells. This supports a route for hidden-state changes. Numerical interpretation at 1B and any behavioral effect remain unverified. No old GPU rerun is needed to establish this limitation.

## Method choice

[Meng et al. (2022), §2](https://arxiv.org/abs/2202.05262) compare clean, perturbed and restored runs. [Zhang and Nanda (2024), §§3–6](https://arxiv.org/abs/2309.16042) show sensitivity to corruption, metric and sliding windows. [Heimersheim and Nanda (2024)](https://arxiv.org/abs/2404.15255) explain why opposite intervention directions need separate tests. Accordingly A uses aligned natural substitutions, a fixed block pair, both directions, and continuous complete-answer log odds. B tests attention and feed-forward output contributions only if A succeeds. This avoids a post hoc layer or head search. A cannot establish a unique path. B tests the feed-forward update after the attention path and can miss compensation across layers.

## Frozen internal protocol

Use the competent ten-task count template with two demonstrations and both orders. The 132 three-digit inputs in `SUFFIXES` exclude target and foil suffixes from the archived 264 ten-task blocks. The first 12 are engineering-only, isolated from the remaining 120 by at least two units to avoid input–answer overlap. The suffix list was sampled before inference, then partitioned for this isolation. Rotate prefixes 1–3 and alternate demonstration order. Hold template fixed. Historical selection of counting limits generality.

For example, after “Counting up: 1,458,” compare “ 1459” and “ 459”, both including final newline. Sum teacher-forced log probabilities with the next-token shift. Right padding lies strictly after all scored tokens. Save item IDs, both raw log scores and input tokens. Never interpret these conditional rankings as free-generation accuracy or semantic grouping. A single separator token differs in comma and semicolon inputs. Spaced comma is descriptive because suffix tokenization may change.

- Before intervention require ≥70% strict wins on each plain anchor (whole and suffix), ≥.001 mean joint candidate probability and ≥20% of prompts with absolute log odds below 10 in each of comma, semicolon and spaced. These thresholds screen gross incompetence and saturation. Report the absolute masses even on failure.
- A swaps the separator residual after block 1 between aligned prompts. After block 2 restore all suffix token states from the recipient. Test both roles with a self-swap, matched-norm orthogonal noise at those positions, and the restoration delta placed instead at unrelated early positions starting at zero-based index 2. A separate donor-only test inserts the clean opposite suffix states with the original separator intact. The donor-only change has its natural norm. No projection decoder enters any endpoint.
- Append a letter-copy control to the same prompts. Each direction must retain ≥70% correct between two letter options in every condition, losing at most five percentage points from its clean value. This checks gross collateral damage on one task only.
- Use whole-minus-suffix log probability. Orient both directions toward a predicted comma increase (multiply recipient-comma changes by −1). Require positive mean contrasts for natural donor minus recipient, swap minus clean, swap minus restoration, each active sham minus restoration, and donor-only minus clean. Also require reduced absolute distance to clean under restoration and record overshoots. No ratio is used.
- Resample clusters of consecutive suffix values to keep input–answer collisions together. Carry paired variants and both directions together. Compute item-weighted means for 10,000 draws, seed 270904. For each checkpoint all seven contrasts in both directions must have positive one-sided 98.75% percentile lower bounds. This is one conjunction per checkpoint with a four-checkpoint Bonferroni allocation. The duplicated native contrast counts once. Report descriptive 95% intervals and order-specific means. These intervals reflect item variability conditional on fixed templates and checkpoints.
- Require all four checkpoints to qualify and pass for replication. Failed competence is inconclusive. A failed directional rule with competent controls counts against that joint prediction. Missing results stay missing.
- B repeats the same manipulations at block 2's attention or feed-forward output projections, separately, only for passing checkpoints. The pilot exercises every path. All component estimates are exploratory because they reuse selected data. For a sequential OLMo block, only attention carries the injected separator change into block 2’s suffix positions. Restoring that attention output also resets the input to the position-wise MLP. Its restorative result should therefore match restoring the whole suffix residual. Use this as a structural positive control and investigate any discrepancy. It supplies no independent evidence for a particular head. Restoring the MLP update alone leaves the changed attention contribution on the skip path. Report that effect separately. Attenuations need not add. Do not infer a unique circuit, additive decomposition, magnitude mediation or a training-source effect.

JSON order for `base` is comma, semicolon, spaced. For `plain` it is whole, suffix. For all route matrices it is comma recipient, semicolon recipient. The final axis indexes whole and suffix answers, or correct and incorrect letters. The `norm` field records the size of the restoration edit for each candidate. Pilot results are diagnostics only.
