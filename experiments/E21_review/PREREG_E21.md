# E21 plan: predictability of code's numbers, and prompt-seed intervals for the public models

Written and pushed before any E21 run starts.

## A. Does the whole-line effect come from numbers being unpredictable from context?

Background: `code_resample` (each number in code replaced by a random draw from all of code's numbers) gives
Δβ = +0.374, and +0.276 with the 3-digit bands left out (β_no3). Real code gives +0.002 on β_no3. The paper
suggests that resampled numbers cannot be predicted from their context, so they must be encoded by magnitude.

New arm `code_shuffle`: the same code, with the numbers of each file permuted among that file's own number
positions. The layout and each file's set of numbers are unchanged. File-level regularities survive
(repeated constants, the values a file uses), but local order does not.

Runs: 300M continued pretraining exactly as E18-B and E20. Seeds:
- `code_shuffle` 0, 1, 2
- `code_resample` 2 (seeds 0 and 1 already exist)

Controls are the E18 control runs of the same seeds. The E20 controls reproduced them within 0.012 on β_no3.

Measure: E_no3(arm) = β_no3(arm) − β_no3(control), same seed, end of training, comma prompt, bands 1, 2, 7, 8,
layers 5–11, median over prompt seeds 45–47 (`src/e20_position.py`). β over all six bands and the 3-digit
position are also reported.

Let S = mean E_no3(code_shuffle) and R = mean E_no3(code_resample), both over seeds 0–2.

- Predictability account supported: S ≤ R / 2, and E_no3(code_shuffle) < E_no3(code_resample) in all 3 seeds.
- Predictability account not supported: S ≥ 3R / 4.
- Otherwise: inconclusive.
- If R < 0.1 (resample effect not reproduced on seed 2 together with 0–1), no conclusion is drawn.

## B. Prompt-seed intervals for fixed-direction β in the public models

Same models and readout as Table 14 (`src/e19_mech.py`, ridge probe for log n fit on English prompts). The
readout uses five prompt seeds (45–49) instead of three. Per seed, the joined-minus-spaced gap is
G = β_fixed(`a,b`) − β_fixed(`a, b`). For each model we report the mean of G over the 5 seeds and a 95% t-interval.

Rule, for the group of tokenizers that keep the space and the digits as separate tokens (Llama-3, Qwen2.5,
OLMo-2, Gemma-2): the comma sensitivity counts as present in that group if the interval lies above 0 in at least
half of the group's models that we can run. Otherwise the paper says that it is not distinguishable from
prompt noise in that group. The 9 models with GPT-2-style tokenizers are reported the same way.

Gated models (Llama-3.x, Gemma-2) need a Hugging Face token. If none is available they are left out, and the rule
applies to the models that ran (Qwen2.5 and OLMo-2).
