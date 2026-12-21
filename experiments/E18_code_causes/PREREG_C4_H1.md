# E18 C4 (more formats, context switch) and H1 (counting behaviour): pre-registration

Status: **frozen before any C4 or H1 model was measured** (the commit that adds this file).
Code: `src/beta_fine.FORMATS` (json, csv, latex, pyctx, prosectx), `src/e18_stage_c.py --models c4`,
`src/e18_h1_count.py`. Ideas: [`IDEAS.md`](IDEAS.md) F2, F3, H1. Models for both: the 9 A1 pairs at
300M, 750M, 1B (3 training seeds) and the 25 recipes (1B, seed default). Robust-β protocol as in Stage C.

## C4a: other structured formats (F2)
`json` `{"c1": c1, …, "n":` · `csv` `c1,c1⏎…⏎n,` · `latex` `$c1=c1$, …, $n=`.
Gap present if β(code) − β(no-code) > 0 in ≥ 8 of 9 pairs; absent if ≤ 6 of 9.
Prediction: **latex** shows the gap (it contains `=`). json and csv are reported without a prediction.

## C4b: can context alone switch the mode? (F3)
The standard prompt with a digit-free 6-line Python function before it (`pyctx`), or a digit-free 2-sentence
prose paragraph before it (`prosectx`).
- **Primary:** for the no-code models (9 at 300M–1B), β(pyctx) > β(prosectx) in ≥ 8 of 9 (sign test p = 0.02).
  A code context moves the no-code model toward the code model's near-linear line.
- **Secondary:** the code/no-code gap is smaller with pyctx than with prosectx in ≥ 7 of 9 pairs.

## H1: next-number continuation (behaviour)
"x=a, x=a+1, x=a+2, x=" vs "a, then a+1, then a+2, then". Correct if the first integer is a+3.
100 starts per band × 10 bands × 3 prompt seeds.
- **Primary:** on 4-digit starts (bands 7–9), the code model is more accurate than its no-code partner in the
  `eq` format in ≥ 8 of 9 pairs.
- **Secondary:** in prose the same difference is smaller (code − no-code accuracy gap in prose < in eq) in
  ≥ 7 of 9 pairs.
- Reported: accuracy by band, the median |log10 error| of wrong answers, and across the 25 recipes
  Spearman(log β_eq, 4-digit eq accuracy).
- If accuracy is ≥ 0.98 for all models (ceiling), H1 is uninformative, as A4 was at chance.
