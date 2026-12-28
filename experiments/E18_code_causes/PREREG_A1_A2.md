# E18 Stage A, parts A1 and A2: pre-registration

Status: **frozen before any of these models was measured** (the commit that adds this file).
Already known (not new data): at 1B, training seed "default", robust β is 0.91 for dolma1_7 and 0.55 for
dolma1_7-no-code (E16). Code: `src/e18_stage_a.py`. Overall plan: `experiments/E18_code_causes/PLAN.md`.

## Question
- **A1.** Does removing code lower β at every model size and in every independent training run?
  (Replication across training seeds and sizes = stronger ground for causation than one pair.)
- **A2.** When during training does the code / no-code gap appear?

## Models (DataDecide; identical recipes except that code is removed)
- A1: dolma1_7 vs dolma1_7-no-code at 60M, 150M, 300M, 750M, 1B × 3 training seeds
  (default, small-aux-2, small-aux-3; for 1B default, large-aux-2, large-aux-3) = 15 matched pairs.
  Each pair uses the **latest checkpoint step that both recipes have** for that training seed (the aux
  runs of some sizes stop earlier or use other step counts; pairs are always matched).
- A2: 150M, training seed default, both recipes, the shared checkpoints nearest to 1/8, 2/8, …, 8/8 of
  training (steps 5000 … 38157).

## Measurement (unchanged β protocol)
`src/beta_fine.run_model`: prompts `a=a,b=b,c=c,n=` style, 10 bands, correct-copy filter, prompt seeds 45–47,
100 prompts per band, float32 on CPU. **Robust β** = `fit_continuous` on bands 1,2,4,5,7,8 using stored PC1,
mean over hidden-state layers round(5L/16)…round(11L/16) (L = number of layers: 16 → 5–11, 12 → 4–8),
median over the 3 prompt seeds.

## Predictions and tests
- **A1 primary:** Δ = β(dolma1_7) − β(no-code) > 0 in the 15 matched pairs. One-sided sign test, p < 0.05
  (needs ≥ 12 of 15 positive).
- **A1 per size:** "replicates at size S" if Δ > 0 in 3 of 3 training seeds. Reported for every size.
  The smallest size where it replicates is where Stage B can train from scratch.
- **A2 (descriptive, one training seed):** we report Δ at each checkpoint. Hunch: the gap is already
  present by 1/4 of training and grows with tokens seen (code has an effect that accumulates), rather
  than appearing only at the end.

## Verdicts
- A1 **REPLICATES** if the sign test passes; **FAILS** if fewer than 9 of 15 pairs are positive;
  **MIXED** otherwise. If it fails, the 1B result is not reliable ground for the code story and Stage B
  must be redesigned.
