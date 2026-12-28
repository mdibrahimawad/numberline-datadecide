# E18 C3: which part of the `n=` format gives the compression?

Pre-registration: [`PREREG_C3_D1_B10.md`](PREREG_C3_D1_B10.md) (frozen bba1fbd). Code: `src/e18_stage_c.py --models c3`,
formats in `src/beta_fine.FORMATS`. Data: `results/e18/c/{eqsp,eqnl,colon,equals}/`, `results/e18/c_report.json`.
RunPod A100, 2026-12-21. 41 models per format (9 A1 pairs at 300M/750M/1B + 25 recipes; shared 1B models once).

## Pre-registered tests (9 pairs: 300M, 750M, 1B × 3 training seeds)
Gap present if β(code) − β(no-code) > 0 in ≥ 8/9; absent if ≤ 6/9.

| Format | Prompt | pairs > 0 | mean Δ | Verdict |
|---|---|---|---|---|
| standard (reference) | `c1=c1,c2=c2,c3=c3,n=` | 8/9 | +0.30 | present |
| `eqsp` | `c1 = c1, c2 = c2, c3 = c3, n =` | 6/9 | +0.09 | **absent** |
| `eqnl` | `c1=c1⏎c2=c2⏎c3=c3⏎n=` | 7/9 | +0.13 | between |
| `colon` | `c1:c1,c2:c2,c3:c3,n:` | 7/9 | +0.24 | between |
| `equals` | `c1 equals c1. … n equals` | 4/9 | −0.02 | **absent** |
| prose (Stage C) | `c1 is c1. … n is` | 6/9 | +0.05 | absent |

- **"The `=` sign is the trigger": not supported.** The gap is absent for `eqsp` (the same `=`, with spaces).
- **"Symbol lists without spaces": partly supported.** `eqnl` and `colon` are in the in-between zone (7/9),
  and `eqsp` is absent as predicted.

## 25 recipes: median robust β with code / without code
| Format | with code (7) | without code (18) | r(code share, log β) |
|---|---|---|---|
| standard `5=5,` | 1.04 | **0.48** | 0.89 |
| `colon` `5:5,` | 0.92 | **0.52** | 0.73 |
| `eqnl` `5=5⏎` | 1.18 | 0.91 | 0.78 |
| `eqsp` `5 = 5,` | 1.16 | 0.90 | 0.69 |
| `equals` | 1.05 | 0.94 | 0.35 |
| prose | 1.14 | 0.96 | 0.59 |

α_OLS vs log β within the 18 zero-code recipes: −0.20 (standard), −0.08 (colon), −0.01 (eqsp), +0.41 (eqnl),
+0.28 (equals), −0.46 (prose). There is no consistent α link.

## Reading
- The strong compression of no-code models (β ≈ 0.5) appears for **dense, symbol-joined lists with no spaces**:
  `5=5,7=7,…` and `5:5,7:7,…` alike. Add spaces (`5 = 5, 7 = 7`) or put each pair on its own line, and the
  no-code models are near-linear (≈ 0.9), close to the code models. The `=` sign itself is not the key.
- So the code effect on β is about **numbers packed into tight token sequences** (`5=5,7=7`), where a number
  directly touches punctuation on both sides. Code is full of such sequences (`a[3]=7;`, `f(2,4)`, `x=1,y=2`).
  Natural text rarely has them.
- The 750M pairs are the least consistent in every format (2 of 3 often negative), as in A1.
- Next tests: the C4 formats (JSON with spaces, CSV without spaces, LaTeX) and Stage B arm 10 (`x=n` in text).
