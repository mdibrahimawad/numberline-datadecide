# E18 H1: does β show in behaviour? Next-number continuation (counting)

Pre-registration: [`PREREG_C4_H1.md`](PREREG_C4_H1.md) (frozen 1f13e81). Code: `src/e18_h1_count.py`.
Data: `results/e18/h1/*.json`, `results/e18/h1_report.json`. RunPod A100, 2026-12-21.

Task: "x=a, x=a+1, x=a+2, x=" (eq) or "a, then a+1, then a+2, then" (prose). Correct if the model
continues with a+3. 100 starts per band × 10 bands × 3 prompt seeds. Accuracy is not at ceiling for 4-digit
starts (0.87–0.99), so the test is informative, unlike A4.

| Test | Result | Verdict |
|---|---|---|
| **Primary:** code model more accurate on 4-digit starts in the eq format, ≥ 8 of 9 pairs (300M–1B) | **9 of 9** (+0.001 to +0.08) | **passes** |
| Secondary: the code advantage smaller in prose than in eq, ≥ 7 of 9 | 4 of 9 | fails: the advantage is the same in both formats |
| 25 recipes: Spearman(log β_eq, 4-digit eq accuracy) | ρ = 0.70 (p = 0.0001); prose 0.70 | reported |
| (exploratory) the same within the 18 zero-code recipes | ρ = 0.26 (p = 0.29) | — |
| (exploratory) Spearman(code share, 4-digit accuracy), 25 recipes | 0.77 (eq), 0.77 (prose) | — |

1B example, 4-digit accuracy (eq / prose): dolma1_7 0.98–0.99 / 0.92–0.94; no-code 0.93 / 0.87–0.89.
No-code 1B by band (eq): 1.00 up to 3 digits, then 0.96, 0.91, 0.93.

**Reading.** Models trained with code count better with 4-digit numbers, in every training seed and size
from 300M up. But the advantage is the same in plain English, where β barely differs. So the behavioural
benefit of code is general, while the β difference is format-specific (Stage C). Across recipes,
accuracy follows code share (0.77) more than β, and within the no-code recipes β does not predict it
(0.26). β (as measured) is not the mechanism behind the counting advantage. Both follow code.
