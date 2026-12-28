# E17: does the efficient-coding prediction of β match robust β?

**Question.** Efficient coding says frequent numbers get more room: the predicted number line is the
running total of number counts (raised to q). Fitted with the same curve on the same 6 inside-length
groups, it predicts a β from the training data alone. Does it match robust β (E16)?

**Status.** Done (2026-12-20). Pre-registration frozen at commit b58a9bc, before running; no deviations.
Code: `src/e17_efficient_coding.py`. Output: `results/e17/results.json`. Runs in seconds (exact E04 counts).

## Result: NOT SUPPORTED (pre-registered verdict)

| Test (x = log10 predicted β) | q = 1 (infomax) | q = 1/2 | q = 1/3 | Best of 3 vs shuffled β |
|---|---|---|---|---|
| All 25 | +0.03 | **+0.75** | +0.70 | p = 0.001 |
| Within family | −0.10 | +0.54 | +0.48 | p = 0.044 |
| Controlling for code share | −0.03 | +0.01 | −0.00 | p = 0.99 |
| **18 zero-code recipes (key)** | **−0.06** (primary, p = 0.60) | −0.08 | −0.11 | p = 0.92 |
| Leave-one-family-out RMSE / mean-only | 1.10 | 0.73 | 0.83 | — |

**Reading.** With q = 1/2 or 1/3, the prediction tracks β across all 25 models (r ≈ 0.7), but only
because code share drives both: r(code share, prediction q = 1/2) = 0.82, r(code share, β) = 0.91. Controlling for
code share, the correlation is 0.01. Among the 18 recipes without code it is slightly negative. The
infomax version (q = 1) fails everywhere. So **frequency, even turned into a predicted number line, does
not explain β beyond code share**. This agrees with E05 (old β), E07 (count features) and E16 (how
numbers appear).
