# E18 C4: other structured formats, and can context switch the mode?

Pre-registration: [`PREREG_C4_H1.md`](PREREG_C4_H1.md) (frozen 1f13e81). Code: `src/e18_stage_c.py --models c4`,
formats in `src/beta_fine.FORMATS`. Data: `results/e18/c/{json,csv,latex,pyctx,prosectx}/`,
`results/e18/c_report.json`. RunPod A100, 2026-12-21. 41 models per format (9 A1 pairs at 300M/750M/1B and
the 25 recipes).

## C4a: other formats (9 pairs; gap present if Δ > 0 in ≥ 8/9, absent if ≤ 6/9)
| Format | Prompt | pairs > 0 | mean Δ | Verdict | median β: with code / without (25 recipes) |
|---|---|---|---|---|---|
| standard | `5=5,7=7,n=` | 8/9 | +0.30 | present | 1.04 / **0.48** |
| `latex` | `$5=5$, $7=7$, $n=` | 8/9 | +0.11 | **present (as predicted)** | 1.21 / 0.94 |
| `json` | `{"5": 5, "7": 7, "n":` | 5/9 | −0.02 | absent | 1.08 / 1.03 |
| `csv` | `5,5⏎7,7⏎n,` | 5/9 | +0.10 | absent | 1.03 / 0.90 |

The LaTeX prediction holds, but the gap there is a third of the standard one. JSON (with spaces) shows no gap.
CSV (no spaces, but one pair per line) shows a small one. All three agree with C3: the strong compression needs
a **long run of numbers and symbols without spaces or line breaks**.

## C4b: a code or prose paragraph before the standard prompt
| Test | Result | Verdict |
|---|---|---|
| **Primary:** no-code models (9, 300M–1B), β(after Python) > β(after prose) | **9 of 9** (by +0.09 to +0.16) | **passes** |
| Secondary: the code/no-code gap smaller after Python than after prose, ≥ 7/9 | 4 of 9 | fails |
| (exploratory) 18 no-code recipes, β(after Python) > β(after prose) | 11 of 18; medians 0.52 vs 0.48 | weak |

| robust β (300M–1B, 9 models each) | no context (standard) | after Python | after prose |
|---|---|---|---|
| code models (dolma1_7) | 0.86–0.95 | 0.62–1.03 | 0.48–0.78 |
| no-code models | 0.36–0.61 | 0.44–0.71 | 0.31–0.58 |

**Reading.** A short Python function before the prompt makes the no-code model's line slightly less compressed
(9/9 models, about +0.1). Context can push it toward "code mode", but only a little. A prose paragraph before the
prompt makes **both** models more compressed (the code models drop from ≈ 0.9 to ≈ 0.7). So the gap does not shrink:
context moves both models the same way. β in this prompt depends on what comes before it, not only on the
model's training data.

## α
r(α_OLS, log β) within the 18 zero-code recipes: json 0.07, csv −0.15, latex 0.09, pyctx 0.14, prosectx −0.24.
No format shows an α link among the no-code recipes.
