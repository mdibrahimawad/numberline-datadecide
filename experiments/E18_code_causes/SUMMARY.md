# E18 summary: what about code makes the number line less compressed?

**Status: done (2026-12-22).** All models are from the DataDecide suite. β is the robust β of
[RESULTS_STAGE_A.md](RESULTS_STAGE_A.md): β ≈ 1 is a linear number line, lower β means large numbers are squashed
together. α (OLS and MLE) is the number-frequency slope of the training data, reported next to every β test.

## The answer in four lines

1. **Code causes less compression.** Matched recipes with vs without code differ (12/15 pairs), and adding code to a
   no-code model raises β (+0.11, +0.10 on two seeds).
2. **Only in packed symbol formats.** No-code models are compressed when numbers sit in dense lists like `x=123,y=45`,
   and near-linear in plain English or with spaces between items.
3. **Not through α.** Interventions that change α do not move β, and β moves when α does not.
4. **What in code does it: layout plus something about its numbers, mechanism open.** Code's layout gives about half
   the effect even with no numbers; moving code's numbers to random places gives 3.4× the code effect; text with its
   own numbers shuffled also works (in prose too). B2 suggested "numbers that cannot be guessed from context", but a
   direct measurement (S1) does not support it: how surprising an arm's numbers are does not predict its effect
   (ρ = −0.33; normal code's numbers are *less* surprising than text's, and the most surprising arm does nothing).

## Evidence, stage by stage

| Stage | Question | Result | Write-up |
|---|---|---|---|
| A1 | Same recipe with vs without code: is β lower without code? | yes, 12/15 pairs, sign test p = 0.018; 3/3 training seeds at 300M and 1B | [RESULTS_STAGE_A.md](RESULTS_STAGE_A.md) |
| A2 | When in training does the gap appear? | by 1/3 of training (≈ 0.25), small at step 5000 | [RESULTS_STAGE_A.md](RESULTS_STAGE_A.md) |
| A3, A4 | A lone number; "which is larger" | no gap for a lone number; comparison at chance for all 1B models | [RESULTS_STAGE_A.md](RESULTS_STAGE_A.md) |
| C | Is it the copy filter or the prompt format? | not the filter (no-filter 14/15, p = 0.0005); the gap is the `=` format: no-code β ≈ 0.48 in `x=n` vs 0.96 in English; code models ≈ 1 everywhere | [RESULTS_STAGE_C.md](RESULTS_STAGE_C.md) |
| C3 | Which part of the `=` format? | not the `=` sign: `5:5,` is as compressed (0.52); a space or line break between items lifts no-code models to 0.90–0.91 | [RESULTS_C3.md](RESULTS_C3.md) |
| C4 | Other formats; code vs prose context before the prompt | LaTeX gap small (8/9), JSON and CSV none (5/9); a Python paragraph before the prompt raises no-code β in 9/9 models (≈ +0.1) | [RESULTS_C4.md](RESULTS_C4.md) |
| D1 | Does `=` exposure in the data explain β? | weakly among no-code recipes (ρ = 0.41, p = 0.046); code raises it only 1.35% → 1.90%, far too little | [RESULTS_D1.md](RESULTS_D1.md) |
| P1 | Is information lost, or only laid out differently? | laid out differently: a 5-PC read-out decodes numbers equally well; only PC1 is compressed (15/15 pairs, `=` only) | [RESULTS_P1.md](RESULTS_P1.md) |
| H1 | Does it show in behaviour? | code models continue 4-digit counts better (9/9 pairs), but in both formats alike | [RESULTS_H1.md](RESULTS_H1.md) |
| B1 | Does adding code cause higher β? (continued pretraining, no-code 300M, 300M tokens) | yes: +0.111 / +0.100 on β_eq vs control, seed noise ≈ 0.03; no rise in prose | [RESULTS_B1.md](RESULTS_B1.md) |
| B2 | Which part of code? (9 arms × 2 seeds) | see below | [RESULTS_B2.md](RESULTS_B2.md) |
| S1 | Are the numbers that raised β the surprising ones? (start model's surprisal on every arm, no training) | no: moving numbers makes them more surprising (+5 bits), but surprise does not predict the effect (ρ = −0.33, pre-registered rule: against) | [RESULTS_S1.md](RESULTS_S1.md) |

## B2 in one table (effect on β_eq vs control; verdict needs both seeds)

![Effect of each arm on β](../../results/e18/figures/fig_b2_effects.png)

Recompute with `python -m src.e18_b2_analysis` (CPU, seconds; reads only committed results).

| Arm | Mean effect | Verdict | What it rules in or out |
|---|---|---|---|
| code with numbers moved to random places | +0.359 | reproduces | random placement of code's numbers makes the effect much larger |
| code without powers of 2 | +0.114 | reproduces | special constants are not the cause |
| text with shuffled numbers | +0.082 | reproduces (prose too) | a route without code: numbers that do not fit their context |
| code with no numbers | +0.057 | partial (≈ half) | about half of the code effect is the layout alone |
| text with `name=n` | +0.021 | partial (≈ none) | the `=` format alone is not enough |
| counting sentences | +0.013 | partial (≈ none) | ordered sequences do not do it |
| math text | +0.008 | partial (≈ none) | math is not code here |
| arithmetic sentences | +0.007 | removes | operations on numbers do not do it |
| text with code's numbers | −0.030 | removes | code's number distribution (α) does not do it |

α across arms: ρ(effect, Δα_OLS) = 0.24, ρ(effect, Δα_MLE) = 0.24 (p = 0.51); the pre-registered α criterion
(ρ ≥ 0.6 and text-with-code's-numbers reproduces) fails on both counts.

## What this means for the α–β result

Across the 25 recipes α_OLS and β correlate (r = +0.75 at layer 8). E18 shows this correlation runs through code:
code both flattens α_OLS (code's numbers −1.04 vs text −1.20) and, separately, raises β. Within zero-code recipes α
does not track β (Stage C), and in training, α moves without β (counting, math) and β moves without α (shuffled
text, code with no numbers). α is a marker of code here, not a cause.

## Limits and next steps

- Causal runs use one base model (no-code 300M), 300M tokens, 2 seeds.
- Next, in order of value: a third seed for the five key arms; the key arms on the 1B model; a dose test (code numbers
  moved gradually more); a test of the S1 idea that numbers fetched from the same document matter (text with
  numbers swapped *between* documents vs *within* one); a behavioural test of reading values from packed formats
  (JSON, tables). See [IDEAS.md](IDEAS.md).

## Cost

About 37 GPU-hours on RunPod (A100 80GB at $2.24/h for 28.4 h; two H100 80GB for 4.8 h and 4.2 h); ≈ $90 for Stage B in all.
