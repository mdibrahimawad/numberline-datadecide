# E18 Stage C results: is the code effect tied to the code-like copy prompt? (RunPod A100, 2026-12-20/21)

Pre-registration: [`PREREG_C.md`](PREREG_C.md) (frozen 8c78e2a). Data: `results/e18/c/<condition>/`,
`results/e18/c_report.json`, logs `results/e18/pod_logs/e18-c-*.log`. 53 models per condition
(30 A1 models + 25 recipes; `dolma1_7__1B__default` is shared, and so is the no-code 1B default).

## Verdicts (pre-registered tests)
Δ = β(dolma1_7) − β(dolma1_7-no-code), 15 matched pairs (5 sizes × 3 training seeds).

| Condition | Prompt | Δ > 0 | p (one-sided sign) | Verdict |
|---|---|---|---|---|
| standard (Stage A1) | `c1=c1,c2=c2,c3=c3,n=`, copy filter | 12/15 | 0.018 | replicates |
| **C2 eqnf** | standard prompt, **no copy filter** (identical prompts for both models) | **14/15** | **0.0005** | **passes: the gap is not caused by prompt selection** |
| **C1 prose (primary)** | `c1 is c1. c2 is c2. c3 is c3. n is` | 11/15 | 0.059 | **MIXED** (needs ≥ 12 for GENERAL, ≤ 8 for FORMAT-BOUND) |
| C1 arrow | `c1 -> c1⏎…⏎n ->` | 10/15 | 0.15 | MIXED |

25 recipes (secondary): r(code share, log β_prose) = 0.59 (> 0.5, passes); r(code share, log β_arrow) = 0.37;
r(code share, log β_eqnf) = 0.89. r(log β_standard, log β_prose) = 0.63 over 25 but **0.04 within the 18
zero-code recipes** (eqnf: 0.99).

## What the numbers look like
| robust β | standard `=` prompt (no filter) | prose | arrow |
|---|---|---|---|
| dolma1_7 1B (3 training seeds) | 0.91, 0.92, 0.93 | 1.05, 1.26, 1.11 | 1.05, 1.17, 1.13 |
| no-code 1B (3 training seeds) | 0.55, 0.61, 0.54 | 0.90, 0.99, 1.27 | 0.93, 0.88, 1.08 |
| dolma1_7 300M | 0.86, 0.95, 0.88 | 1.03, 1.08, 0.88 | 1.05, 1.01, 0.98 |
| no-code 300M | 0.36, 0.43, 0.60 | 0.90, 1.06, 0.99 | 0.68, 1.21, 0.71 |
| median of 25 recipes: with code / without code | 1.04 / 0.48 | 1.14 / 0.96 | 1.06 / 0.98 |

Mean Δ over the 15 pairs: standard ≈ +0.23; prose +0.06; arrow (without the failed fit below) ≈ +0.10.

## Reading
1. **The gap is real for the standard prompt, not a selection artefact.** With identical prompts for both
   models (no copy filter), 14 of 15 pairs keep the gap, now at every size including 60M.
2. **The gap is mostly a property of the `=` prompt.** Models trained with code have about the same β in
   every format (≈ 0.9–1.2). Models trained without code are strongly compressed **only in the `n=` format**
   (≈ 0.5) and nearly as linear as code models in plain English or arrow lists (≈ 0.9–1.0). In plain
   English the remaining gap is small (+0.06 on average, 11/15 pairs) and pre-registered as MIXED.
3. So the better description is not "code makes the number line less compressed" but **"without code, the
   model represents numbers in `x=n` contexts in a compressed way. With code (where `x = n` is everywhere),
   that context gets the same near-linear line as plain text."** This fits A3: with a lone number in
   `x = n`, both models are near-linear. The compression appears in the `c=c,` copy list, which no-code models
   have rarely seen.
4. α: over 25 recipes α_OLS tracks log β only in the `=` format (r = 0.64; prose 0.32, arrow 0.20). In the
   zero-code recipes it is negative or near zero in every format. α_MLE is unrelated (−0.20 … 0.44).

## Problems met
- One fit failed: arrow, no-code 60M small-aux-2 (β = 134, a PC1 with no smooth trend; only 1891 of 3000
  prompts copied correctly). It counts as a negative pair in the sign test (conservative) and is left out
  of the mean.
- The first pod's training jobs failed (missing `modal` package; then out of memory). Neither affected Stage C.

## Consequence for Stage B (as pre-registered)
Stage B keeps both `eq` (primary) and `prose` β. Arm effects are read separately per format. Given C, the
most informative contrasts are: arm 1 (real code) vs arm 2 (code with numbers replaced by names: same `x = …`
syntax, no numbers) vs the English arms 5 and 6 (numbers in operations, no code syntax).
