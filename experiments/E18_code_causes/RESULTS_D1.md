# E18 D1: does exposure to numbers next to `=` in the training data predict β?

Pre-registration: [`PREREG_C3_D1_B10.md`](PREREG_C3_D1_B10.md) (frozen bba1fbd). Code: `src/e18_eq_context.py`.
Data: `results/e18/d1/<recipe>.json` (counts, first 400 E03 windows ≈ 105M tokens per recipe, about
1.5–2M numbers each), `results/e18/d1_report.json`. Run on 2026-12-21 (CPU, this container).

## Pre-registered tests (β_eq = robust β, E06)
| Test | Result | Verdict |
|---|---|---|
| **Primary:** 18 zero-code recipes, Spearman(share of numbers right after `=`, log β_eq) > 0 | ρ = **+0.41**, one-sided p = **0.046** | **passes (barely)** |
| Secondary 1: 18 zero-code, Spearman(share after `=`, format penalty log β_prose − log β_eq) < 0 | ρ = −0.29, one-sided p = 0.12 | not significant (right direction) |
| Secondary 2: all 25, partial r with log β_eq controlling for code share > 0 | r = +0.32 | passes (direction) |

Other classes (reported without a verdict), zero-code Spearman: before `=` 0.28, `=` either side 0.38,
key-value lists 0.30, after `:` 0.16 (all p > 0.1). Over all 25: after `=` 0.63, key-value lists 0.69.

## Size of the exposure differences
| Recipe | code share | numbers right after `=` | robust β |
|---|---|---|---|
| c4 | 0 | 0.24 % | 0.37 |
| dclm-baseline-qc-10p | 0 | 1.52 % | 0.49 |
| dolma1_7-no-code | 0 | 1.35 % | 0.55 |
| dolma1_7 | 15.4 % | 1.90 % | 0.91 |

## Reading
- Among recipes with no code, more `=`-exposure goes with a slightly higher β (the pre-registered primary
  passes at the margin). This fits the Stage C finding that the low β lives in the `n=` format.
- **But `=`-exposure cannot be the whole story.** Code raises the share of numbers after `=` only from
  1.35 % to 1.90 % (dolma1_7-no-code → dolma1_7). Several no-code recipes have as much `=`-exposure as
  dolma1_7-no-code (1.4–1.5 %) and the same low β (≈ 0.5). The code recipes jump to β ≈ 0.9–1.3. A count of
  `=` neighbours does not capture what code adds. The kind of `=` context may matter: in code, numbers after
  `=` are values in programs (assignments, sizes, loops), not `key=value` strings in URLs and tables.
- Stage B arms 1 (real code), 2 (code without numbers) and 10 (text written as `x=n`) test this causally.
