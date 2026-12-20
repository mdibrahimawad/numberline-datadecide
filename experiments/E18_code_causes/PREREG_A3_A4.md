# E18 Stage A, parts A3 and A4: pre-registration

Status: **frozen before any model was measured with this code** (the commit that adds this file; a smoke
test on the 4M model, with tiny settings, only checked that the code runs). Code: `src/e18_context_behaviour.py`.

## Models
1B dolma1_7 and dolma1_7-no-code, training seeds default, large-aux-2, large-aux-3, final step 69369
(3 matched pairs). A4 secondary: all 25 DataDecide 1B recipes, seed default.

## A3: is the code effect tied to code context? (H5: general change vs local)
For prompt seeds 45–47: 100 numbers per β band (10 bands). Each number is read at its last token in 4 code
lines (`x = n`, `SIZE = n`, `    return n`, `value: n`) and in 4 sentences ("There were n", "In total we
counted n", "The box held n", "They found n"). The 4 templates' states are averaged; per layer, PCA PC1
(oriented to rise with n), `fit_continuous` on bands 1,2,4,5,7,8; mean of layers 5–11; median over the
3 prompt seeds. Gives β_code-context and β_text-context per model (no correct-copy filter: nothing is generated).

Per training seed: Δ_code = β_code(dolma1_7) − β_code(no-code), Δ_text likewise.
- **General change (H5-like):** Δ_text > 0 in 3 of 3 seeds. The code-trained model's number line is less
  compressed even in plain sentences.
- **Stronger in code context:** Δ_code − Δ_text > 0 in 3 of 3 seeds.
- Both, one or neither can hold; all are reported.

## A4: does behaviour follow β?
Few-shot prompt (3 fixed examples), "Q: Which is larger, a or b?\nA:"; correct if log P(" larger") >
log P(" smaller"). Pairs inside one digit length: β bands 1,2,4,5,7,8 × ratio 1.05 and 1.15 × 50 pairs ×
3 prompt seeds = 1,800 pairs; order random.
- **Primary:** the code model is more accurate on 4-digit pairs than its no-code partner in 3 of 3 seeds
  (less compression → big numbers easier to tell apart).
- **Secondary:** across the 25 recipes (seed default), Spearman(robust β, 4-digit accuracy) > 0, p < 0.05.
