# E18 S1 pre-registration: are the numbers in each Stage B arm surprising, and does that predict the β effect?

Written 2026-12-22, after Stage B2 finished and **before** any surprisal was computed. Code: `src/e18_s1_surprise.py`.

## Why

Stage B2 ([RESULTS_B2.md](RESULTS_B2.md)) suggested that β rises when training data has numbers that cannot be
predicted from their context (code with numbers moved to random places +0.359, text with shuffled numbers +0.082),
and not with predictable numbers (counting, arithmetic, math). That was inferred from how the arms were built;
predictability was never measured. S1 measures it.

## Measurement (no training)

- **Model:** the Stage B start model, `allenai/DataDecide-dolma1_7-no-code-300M@step45787-seed-default` (the model
  whose training the arms changed), float32, CPU.
- **Data:** for each of the 11 Stage B arms (control + 10), documents built with the same sources, transforms,
  number pool and random-number seeds as training seed 0 (`src.e18_stage_b`): 8 source windows per source, each
  document cut to its first 1024 tokens, documents in order until 60k source tokens (cut from 120k before running, for speed). Arms built from the same
  source (control, text_shuffle, text_codemix, text_eq; code, code_resample, code_nospecial, code_names) use the
  same documents, so their numbers can be paired one by one.
- **Number surprisal:** for every number (the Stage B number regex), the sum over its tokens of −log2 p(token |
  everything before it in the document), in bits. A token counts for a number if its character span overlaps the
  number.
- **Arm score S:** mean number surprisal over all numbers of the arm. ΔS = S(arm) − S(control).

## Tests and decision rules

1. **Manipulation check (paired, same document and same number position).** Moving numbers makes them more
   surprising: mean paired difference > 0 and Wilcoxon p < 0.01 for code_resample vs code and for text_shuffle vs
   control. If either fails, the predictability account of B2 is in trouble whatever test 2 shows.
2. **Primary: does surprise predict the β effect across arms?** Spearman ρ between ΔS and the B2 effect E (mean of
   2 seeds, from `results/e18/b2_final.json`) over the 9 arms that have numbers (code_names has none and is left
   out). **Supported:** ρ ≥ 0.6. **Against:** ρ ≤ 0.2. In between: inconclusive.
3. **The text_codemix puzzle.** Prediction: text_codemix numbers are less surprising than text_shuffle numbers
   (ΔS lower), because code's number pool is mostly 0 and 1. If text_codemix is as surprising as text_shuffle or
   more, the puzzle stands and surprise alone cannot explain B2.

## Secondary (descriptive, reported whatever they show)

- The same Spearman with surprisal per number token (instead of per number), and with numbers of 3+ digits only.
- Surprise by number length (1, 2, 3, 4+ digits) per arm.
- Surprise of the non-number tokens per arm (how predictable the rest of the text is).

## Limits known in advance

- 9 arms only: even ρ = 0.6 has p ≈ 0.09. This test can contradict the account clearly but can only support it.
- The control text comes from the start model's own training recipe, so its surprisal may be low partly from
  having seen similar text; paired tests (same documents) are not affected.
- Surprise of the start model is the learning pressure at the start of training only; it changes as the model
  trains.
