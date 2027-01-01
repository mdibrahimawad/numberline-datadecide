# Offline continuation audit and new sensitivity studies

These analyses are retrospective, based on ca1b916. Reproduce from the repository root using Python 3.12, NumPy 1.26.4, SciPy 1.14.1, tokenizers 0.21.4 and pytest. This directory belongs to the full research checkout. A standalone GPU package need not contain its historical inputs.

```bash
OPENBLAS_NUM_THREADS=1 python -m pytest -q next/history/test_history.py
OPENBLAS_NUM_THREADS=1 python next/history/recheck.py
python next/history/layout_screen.py
```

## Independent verification

Verified all 314 input digests in results/acl_validation/training/inputs.csv. Refit the 72 rows of pairs.csv independently from archived PC1 arrays, checking β, P3 and β excluding the two three-digit bands. Largest absolute discrepancy 0.000000631. See reconstruction.csv. This verifies arithmetic conditional on stored PC scores, without reproducing PCA, training, inference, every auxiliary metric or HPC. The solver profiles the intercept and scale with a 121-point log-β grid then local refinement. See src/acl_validation/training.py and geometry.py for the original analysis. The code uses mean across layers 5–11 then median over prompt seeds 45–47. It differences the two arm summaries within a continuation seed, holding joined tests fixed.

## Problem 5 • training uncertainty and measurement uncertainty

**A. More paired continuation seeds** would directly reduce uncertainty conditional on the original parent. Each additional pair needs 599,785,472 input tokens. A two-sided sign test needs at least six nonzero pairs even to make .05 attainable. This is a resolution limit, not a power analysis or a stopping rule. Three extra pairs require 1,799,356,416 tokens. At the illustrative $25 and $0.91/hour with $5 reserved this would require over 22,700 input tokens/s sustained including evaluation. There is no verified throughput or memory benchmark for these training jobs on the proposed card. Original data streams are unavailable here. Defer. Freeze a fresh sample count from precision and cost before any future runs. Keep the original staged expansions separate. See experiments/PLANS_AND_DEVIATIONS.md and experiments/E18_code_causes/PREREG_E19.md lines 63–98. The 1B plan originally covered one seed and expanded to three. The plans and results first entered version control together.

**B. Comparison on shared initial attempts** is partially recoverable without weights. See src/beta_fine.py lines 97 and 231–273. Regenerate all 1,000 slots in order. Changing the final target proves the first attempt failed. A group with k changed slots must have at least k initial failures, so its first min(k,3) logged failures must be first attempts. If any failure occurred, the first log also identifies a first attempt. These known failures bound possible successes above. When all rejections are accounted for, every other slot succeeded initially. Otherwise all initial failures appear among three logged examples or the first three occur in increasing slot order. In the latter case only unaffected slots before that third failure are guaranteed. Intersect the guaranteed masks, and separately intersect upper masks. common_slots.csv records both counts and the guaranteed bitmap for every band. This proof assumes the published RNG and slot ordering generated the archive. Tests include 2,187 retry-count patterns with repeated targets and prompt collisions.

| Joined minus comparator | Original Δβ | Certified initial-success Δβ | Support |
|---|---:|---:|---|
| 1B spaced | +.26797 | +.26948 [−.02477, .56372] | 5,365 of 5,400 paired slots, minimum 96/100 |
| 300M spaced | +.08008 | Incomplete | 3,927 of 9,000 guaranteed, one empty cell |
| 300M semicolon | +.08471 | +.07389 [.01462, .13317] | 6,225 of 9,000 guaranteed, minimum 3/100 |

For the 1B comparison both bounds agree in every one of the 54 cells. This identifies the entire six-band first-success intersection under the archived procedure. Matching only final targets would include four additional slots. The corresponding upper counts at 300M are 7,771 (spaced) and 8,389 (semicolon), much larger than the guaranteed sets. The masks reuse the original filtered PCA axes. Refitting a common-cohort PCA or measuring all failed attempts still requires missing states. Slots count repeated prompts across training seeds. The 300M subset is highly selective. For spaced seed 1 the sign changes to −.0542 and seed 3 has insufficient support. Do not average only surviving seeds. This sensitivity cannot rule out selection effects. paired.csv retains incomplete results. intervals.csv reports descriptive paired t intervals, deletion ranges and unadjusted sign tests. In the primary analysis the two-sided sign probabilities are .25 at 1B and .0625 at 300M. These test directions under independent equiprobable signs, while t intervals target means under stronger distributional assumptions. No extra training seeds were created.

## Problem 1 • source and exposure

**A. Source replacement.** Await the separate H1 results. Its five paired seeds compare equal StarCoder and StackExchange doses replacing C4 in the same slot. Check all 20 arms, doses, raw hashes, pilot, copy support, unconditional and common-success analyses and the interaction before interpretation. The signed swap alone cannot identify which increased relative to C4. This is conditional on a single parent and dose.

**B. Matched punctuation.** The original E18–E19 code transforms documents before truncation and shuffling (src/e18_stage_b.py lines 246–263, 332–373 and 414–449). Counts are regex matches including zero over 30M-token prefixes. Layout summaries use 5M. In exposure.csv joined arms have 0.152–0.271% more matches than spaced for all five seeds and 0–0.0118% more than semicolon, differing in four of five. These are prefix discrepancies, not full-stream counts. A fixed budget does not guarantee equal exposure.

The new synthetic tokenizer screen compares unchanged, numeric edit, identifier edit and both. For 1,000 positive cases all edits preserve length and change only the intended separator ID. For 1,000 negative cases none do. The tokenizer encodes comma-minus together in f(12,-345) and splits semicolon-minus in f(12;-345). The number digits can match while positions change. The historical regex includes optional minus. This is a counterexample to universal alignment, not an estimate of natural prevalence or proof of a material effect on β. A future test should filter complete documents by token alignment across all four edits, match position and syntax roles, counterbalance order, preserve document IDs, balance edit counts, and measure the numeric-only minus identifier-only contrast with unchanged and both controls. Report excluded strata and syntax damage. Matched training is deferred for cost and missing inputs. It tests punctuation specificity, not historical source attribution.

## Other audit observations and literature

- src/e19_mech.py:135 stores squared Pearson correlation as r2_transfer. A predictor y+10 can have correlation 1 and negative predictive R². Label this as association only. Existing archived fixed-axis β does not use this diagnostic for fitting. src/beta_fine.py:194–213 searches for the first integer anywhere in the decoded response, allowing prefixes. The archived filter is first-integer success. It does not certify a literal immediate copy. Neither issue establishes a numerical error in the 72 contrasts.
- [Magnusson et al., DataDecide](https://arxiv.org/abs/2504.11393), §2 and Table 2, vary data recipes and training seeds. Run-to-run noise and data replacement differ from fixed-parent prompt variation.
- [Bouthillier et al., Accounting for Variance in Machine Learning Benchmarks](https://arxiv.org/abs/2103.03098) separate sampling, initialization and hyperparameter variability. Here we can estimate only a subset conditional on the archived procedure.
- [Dror et al., The Hitchhiker’s Guide to Testing Statistical Significance in NLP](https://aclanthology.org/P18-1128/) motivate matching statistical assumptions to the evaluation unit. Training contrasts use pairs of continuations, never a sample size multiplied by prompts or layers.
