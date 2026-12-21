# E18 C3, D1 and Stage B arm 10: pre-registration

Status: **frozen before any C3 model was measured, before any D1 correlation was computed, and before any
arm-10 run** (the commit that adds this file). D1 counting had started (counts only, no β joined).
Code: `src/e18_stage_c.py` (`--models c3`), `src/beta_fine.FORMATS`, `src/e18_eq_context.py`,
`src/e18_stage_b.py` (arm `text_eq`). Ideas behind these: [`IDEAS.md`](IDEAS.md) F1, D1, B2.

Motivation (Stage C): no-code models are compressed (β ≈ 0.5) only in the `c=c,…,n=` copy format and are
near-linear in plain English (≈ 0.96). Code models have β ≈ 1 in every format.

## C3: which part of the `=` format? (inference)
Formats (copy filter on, otherwise the standard robust-β protocol):
`eqsp` `c1 = c1, c2 = c2, c3 = c3, n =` · `eqnl` `c1=c1⏎c2=c2⏎c3=c3⏎n=` · `colon` `c1:c1,c2:c2,c3:c3,n:` ·
`equals` `c1 equals c1. … n equals`.
Models: the 9 A1 pairs at 300M, 750M, 1B (3 training seeds each) and the 25 recipes (1B, seed default).
- Per format: Δ = β(dolma1_7) − β(no-code). **Gap present** if Δ > 0 in ≥ 8 of 9 pairs (one-sided sign
  test, p = 0.02). **Absent** if ≤ 6 of 9.
- **"The `=` sign is the trigger"** is supported if the gap is present for `eqsp` and `eqnl` and absent for
  `colon` and `equals`.
- **"Symbol lists without spaces"** is supported if the gap is present for `eqnl` and `colon` and absent for
  `eqsp`.
- Both, neither or other patterns are reported as they are.
- 25 recipes: r(code share, log10 β) per format, and the median β with / without code.

## D1: exposure to numbers next to `=` in the training data (data side)
For the first 400 E03 windows of each recipe (~105M tokens), every integer is classed by its neighbours
(definitions in `src/e18_eq_context.py`): after_eq, before_eq, eq_any, kv_list, after_colon.
- **Primary:** within the **18 zero-code recipes**, Spearman(share of numbers right after `=`, log10 β_eq) > 0,
  one-sided p < 0.05 (β_eq = the E06 robust β).
- **Secondary 1:** within the 18, Spearman(share_after_eq, format penalty) < 0. The format penalty is
  log10 β_prose − log10 β_eq: more `=` exposure → a smaller penalty.
- **Secondary 2:** over all 25, partial correlation of share_after_eq with log10 β_eq controlling for code share > 0.
- All other classes, and per-million-token rates, are reported without a verdict.
- If the primary fails, exposure to `=` (as counted) does not explain β among the no-code recipes, even
  though code changes the `=` format.

## Stage B arm 10: `text_eq` (the format without code)
No-code text in which every number n is written as `name=n` (name drawn from x, n, k, id, val, num, count,
size, i, v). Same frequencies of numbers as the control, but every number appears after `=`. It is run
with the other arms of Phase 2 (only after the pilot says GO), with the same criteria as PREREG_B:
- **H7 (format alone) supported** if arm 10 reproduces the code effect on β_eq (E ≥ 0.5 · E_code, > 0 in
  both seeds).
- Expected under H7: the effect shows on β_eq, not on β_prose.
This arm is added before any arm other than the two control runs was trained. The control runs finished
before this addendum, and their results (β_eq 0.39 / 0.36 at the end) were seen. They are the same for
every arm and do not bear on arm 10.
