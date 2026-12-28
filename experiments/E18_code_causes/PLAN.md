# E18: what about code makes β higher (less compression)?

Found so far: models trained without code compress big numbers more (β ≈ 0.48) than models with code
(β ≈ 0.9–1.3); Dolma with code 0.91 vs the same Dolma without code 0.55. Counts, totals, shares,
co-occurrence and efficient coding do not explain it (E05, E07, E16, E17).

## Hypotheses
| # | Hypothesis |
|---|---|
| H1 | Frequency: code's number mix (many 0/1, small numbers) |
| H2 | Operations: numbers compared / added / subtracted need equal spacing |
| H3 | Counting order: loops and indexes teach equal "next number" steps |
| H4 | No "kinds": text numbers cluster by type (years, prices); code numbers are plain values |
| H5 | Not numbers: code changes the model in general |
| H6 | Special constants (255, 1024, powers of 2) |
| H7 | Format / tokenization of numbers next to symbols |
| H8 | Math data, not code |

## Stage A (no training)
A1 replication across sizes and training seeds; A2 when in training; A3 number in code vs text context;
A4 behaviour (number comparison); A5 code profile. Each part is pre-registered before it is run.

## Full roadmap (updated 2026-12-20 after Stage A)

| Stage | What | Pre-registration | GPU time (A100) | Cost | Status |
|---|---|---|---|---|---|
| A | A1 code vs no-code at 5 sizes × 3 seeds; A2 checkpoints; A3 context; A4 behaviour | `PREREG_A1_A2.md`, `PREREG_A3_A4.md` | 1.8 h | ~$3 | **done**: A1 replicates (12/15) |
| C | same 30 A1 models + 25 recipes with (1) plain-English copy prompt, (2) arrow-list prompt, (3) standard prompt without copy filter | `PREREG_C.md` | ~3 h | ~$5 | queued |
| B1 | pilot: continued pretraining of no-code 300M, arms control vs code, 2 data seeds, 300M tokens each | `PREREG_B.md` | ~10 h | ~$20 | queued |
| B2 | 8 more arms (code without numbers, randomised numbers, text with code's number mix, English operations, counting, math, no special constants, shuffled numbers) × 2 seeds | `PREREG_B.md` | ~35 h | ~$65 | runs only after B1 says GO |
| D | write-up: one DataDecide-only paper section; figures for A1, A2, C, B | — | 0 | 0 | after B |

Budget: about $100 of the $700 RunPod credit. Every stage reports α (OLS, MLE) next to β.
Rule: each stage is pre-registered (frozen commit) before its models are measured or trained.

## Stage B (training, GPU), as designed
Continue training a no-code model (or train small models from scratch if A1 shows the effect there) on
equal-token arms: control, real code, code with numbers replaced by names, code with numbers shuffled,
text with code's number mix, plain-English operations, counting lists, math only, code without special
constants. Pilot first: control vs real code.

Final design (PREREG_B.md): start from the no-code 300M final checkpoint. Train 300M tokens: 2/3 no-code
replay + 1/3 arm data. 10 arms (0 control … 9 shuffled numbers) × 2 data seeds. β (standard and prose prompt)
measured at 0, 1/3, 2/3 and all of the tokens.

## α in parallel (owner's request, 2026-12-20)
Every test reports α next to β. α = power-law exponent of the training data's number counts, both
versions (line fit OLS, maximum likelihood MLE), from exact counts.
- Stage A: per code/no-code pair, Δα next to Δβ (α is a recipe property, the same at every size);
  A4: the 25-recipe accuracy test is repeated with α in place of β.
- Stage B: α of each arm's added data is measured; test whether Δα across arms predicts Δβ.
  Arms 3 (shuffled numbers) and 4 (text with code's number mix) change α without code operations,
  so they test "α drives β" directly.
Already found (E17 follow-up): line-fit α rises with code share (r = 0.75) and correlates with β
(0.67) across 25 recipes, but not within the 18 no-code recipes (−0.15); MLE α does not change with code.
