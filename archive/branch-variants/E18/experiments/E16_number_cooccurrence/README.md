# E16: does HOW numbers appear (not how often) drive β?

**Question.** Count features (E07) add nothing once code share is controlled. Does the *way* numbers
appear (which numbers sit near each other, and what they are used for: comparison, arithmetic, loops,
indexes, dates, money/units) predict β, especially among the 18 recipes with no code?

**Status.** Done (2026-12-20). Pre-registration frozen at commit b11099a, before β was loaded.
No deviations after freezing. Before freezing (disclosed in PREREG §4a): the pilot showed that years
break the PMI-predicted β, so a version without dates/years was added; the owner made both co-primary.

**Data.** The exact E03 windows: 4,000 × 262,144 tokens per recipe (1.05B tokens, 26.2B in all).
Ran on CPU in the Claude Code cloud container (no paid cloud), about 1.5 h.

**Code.** `src/e16_cooccurrence.py` (counting), `src/e16_sweep.py` (runner), `src/e16_analysis.py`
(metrics, β target, tests, shuffle null), `tests/test_e16.py`. Outputs: `results/e16/`
(`counts/`, `beta_target.json`, `metrics.json`, `tests.json`).

```bash
python -m src.e16_sweep --out results/e16                  # counts (needs huggingface.co)
python -m src.e16_analysis target  --out results/e16
python -m src.e16_analysis metrics --out results/e16
python -m src.e16_analysis tests   --out results/e16
```

## Result: NOT SUPPORTED (pre-registered verdict)

| Test | Result |
|---|---|
| **P1a** PMI-predicted β (all numbers) vs β, 18 zero-code recipes | r = −0.02, one-sided p = 0.52 (needed < 0.025) |
| **P1b** PMI-predicted β (no dates/years) vs β, 18 zero-code recipes | r = +0.13, p = 0.31 |
| Best of 22 metrics, zero-code recipes (**key test**) | best \|r\| = 0.28; shuffled-β 95th pct = 0.62; family-wise p = 0.83 |
| Best metric, controlling for code share | best \|r\| = 0.36; null 0.58; p = 0.50 |
| Best metric, all 25 | best \|r\| = 0.74 (share of numbers used as an index, `a[3]`); null 0.57; p = 0.001 |
| Best metric, within family | best \|r\| = 0.75 (same metric); null 0.63; p = 0.006 |
| Leave-one-family-out | only `share_index` beats predicting the mean (RMSE ratio 0.84) |

**Reading.** Some metrics correlate with β across all 25 models, but only the ones that mark code:
indexing `a[3]`, comparisons and arithmetic barely occur outside code. Once code share is controlled,
or among the 18 recipes without code, every metric is **no better than shuffled β**. Measured on text
only, the best of the 11 metrics reaches |r| = 0.30 across the 25 models (arithmetic share). So *how* numbers appear in text
(their neighbours, their use) does not explain β, just as *how often* did not (E07). The code effect
remains, and E16 cannot tell what inside code causes it: the code-only metrics exist for only 7 recipes
(all Dolma or Dolma mixes).

**Limits.** n = 18 for the key test: a true r below about 0.6 could be missed (80 % power needs
r ≈ 0.62). The PMI-predicted β ranks log-like vs linear-like co-occurrence but is not on β's scale.
The context rules are regex heuristics (checked by eye, not against labels).

Full per-metric table: [RESULTS.md](RESULTS.md).
