# E17 pre-registration: does the efficient-coding prediction of β match robust β?

Status: **frozen before running** (the commit that adds this file). Robust β is already known
(E16, `results/e16/beta_target.json`), but the efficient-coding prediction on the 6 inside-length
groups has never been computed or correlated with it. In E05 the same idea, on the 10 groups and the
old layer-selected β, gave r ≈ 0.

## Prediction from the training data only (no model)
For each recipe: exact counts c(n), n = 0…10000, of the seed-2 100B training stream (E04,
`exact_100b_<recipe>/counts_seed_2.csv`). Unseen numbers count as 0.5. The predicted position is the
running total F_q(n) = Σ_{m≤n} c(m)^q (efficient coding; q = 1 infomax / histogram equalisation,
q = 1/2 minimum absolute error, q = 1/3 minimum squared error). F_q is read at every integer of the 6
inside-length bands (groups 1, 2, 4, 5, 7, 8; ±10 % around 21.5, 46.4, 215, 464, 2154, 4642) and fitted
with `fit_continuous(log10 n − 1, F_q(n))`, the same curve as β. Result: **pred_q** (`src/efficient_coding.coded_beta`).

## Target
Robust β from E16: inside-length bands, mean of hidden-state layers 5–11, median of seeds 45–47.

## Tests (all 25 models, no exclusions; x = log10 pred_q, y = robust β)
Pearson and Spearman over 25; within family (family-demeaned); partial on code share; among the 18
zero-code recipes; leave-one-family-out RMSE vs mean-only. Chance baseline: 1,000 shuffles of β
(within the 18 for the zero-code test), best |r| over the 3 values of q, per test.

## Prediction and verdict
- **Primary:** pred_1 (infomax) correlates **positively** with robust β among the 18 zero-code recipes,
  one-sided permutation p < 0.05 (10,000 permutations). Higher predicted β (more room for big numbers)
  → higher β.
- **SUPPORTED:** primary holds AND the zero-code family-wise test (best of 3 q) has p < 0.05.
  **PARTLY:** only one of the two. **NOT SUPPORTED:** neither.
- Tests over all 25, within family and partial on code are reported but do not set the verdict.
- Absolute levels (pred_q vs β) are reported but not tested: E16 showed β's level is not robust.

Power: as E16 (n = 18; one-sided α = 0.05 needs a true r of about 0.56 for 80 % power).
