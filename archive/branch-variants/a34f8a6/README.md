# What compresses the number line in language models?

Language models place integers along an internal "number line" in their hidden states. Larger
numbers sit closer together than smaller ones, so the line is **compressed**. This project
measures how compressed it is, and asks what in the training data decides that.

The original hypothesis was that compression follows **how often each number appears in the
training data** (the frequency slope α). After 20 experiments, most with a written plan and decision rule (see
[experiments/PLANS_AND_DEVIATIONS.md](experiments/PLANS_AND_DEVIATIONS.md) for how far their timing can be checked),
the answer is different:

> **We find no effect of number frequency once code is controlled. Code in the training data lowers compression, and the
> part of code that matters is a layout detail: commas directly touching digits (`f(2,482)`). The comma acts through
> parsing: models trained mostly on prose read a 3-digit number after a joined comma partly as a thousands group
> (`1,482`) and place it near 4-digit numbers. Code, where the comma separates list items, moves it back. 2- and
> 4-digit numbers are unaffected. Early transformer blocks read the comma.**

Detailed numbers for every claim below are in [RESULTS.md](RESULTS.md).

## Where to start

| Folder | What is in it |
|---|---|
| `paper/acl/` | ACL (ARR) submission: LaTeX sources, compiled `main.pdf`, figure and table generators (`make_tikz.py`, `make_review_tables.py`, run on `results/`) |
| `results/` | every result file the paper uses (`e16`–`e20`, `datadecide`, ...) |
| `experiments/` | plans and decision rules per experiment (`PREREG*.md`), plus `PLANS_AND_DEVIATIONS.md` |
| `src/`, `runpod_jobs/` | code and the pod scripts that produced the results (`runpod_jobs/e20.sh` is the latest) |
| `aaai_stage/` | cross-family stage-1 data, controls and analyses from the AAAI version |

---

## Key terms

| Term | Meaning |
|---|---|
| **β** | Compression of the number line. Fitted as y = a + s·β^log10(n) on the first principal component of the hidden state. **β = 1 is a logarithmic line**, **β < 1 is compressed beyond logarithmic**, and β > 1 is closer to linear (β = 10 would be fully linear). Higher β means less compression. |
| **Robust β** | β averaged over the middle layers, three prompt seeds and number-length bands, with prompts the model fails to copy removed. This is the main outcome measure. |
| **Fixed-direction β** | β read along a direction learned from plain-English prompts, then applied to other formats. It checks that a change in β is not just PC1 rotating. |
| **α** | Slope of the number-frequency curve in the exact tokens a model was trained on. |
| **Copy prompt** | `5155=5155,812=812,…,4821=`: the model reads the queried number after a list of `n=n` pairs. |
| **Joined vs spaced comma** | `…,812=812,4821=` (comma touching the digits) vs `…, 812=812, 4821=` (comma followed by a space). |
| **Effect E** | β of a trained arm minus β of its matched control (same seed, same token budget). |

---

## The answer in five steps

**1. β is real, reproducible and varies a lot.**
The 25 DataDecide 1B models share architecture, size, tokenizer and token budget, and differ only
in training data. Their β runs from 0.52 to 1.18, with ±0.015 noise across measurement seeds.

**2. Number frequency correlates with β, but only through code.**
- α correlates with β across the 25 recipes (r ≈ +0.56 to +0.75, depending on layer).
- The correlation disappears once the share of code is controlled.
- No α-based formula frozen on DataDecide predicted six new models (Paloma).
- None of these explains anything beyond code share: counts, rarely-seen numbers, co-occurrence, usage context, or efficient-coding predictions.
- Code share alone tracks robust β at r = 0.91.

**3. Code causes less compression.**
- *Matched recipes:* removing code from the same recipe lowers β in 12 of 15 pairs (p = 0.018). The pairs cover 5 sizes × 3 training seeds.
- *Continued pretraining:* we continued training a no-code 300M model with one third of its tokens replaced by code. β rose by +0.12 on average (3 seeds). Text with the same numbers did not raise it.
- *α is not the route:* across 17 training arms, the change in α does not track the change in β (ρ = 0.24).

**4. The part of code that matters is the joined comma.**

All four conditions are code; only the layout differs.

| Code layout | Mean effect on β (3 seeds) |
|---|---|
| code as is | +0.12 |
| minified | +0.12 |
| commas joined (`a,b`) | +0.10 |
| commas spaced (`a, b`) | +0.02 |
| pretty-printed | +0.04 |

- Adding one space after each comma removes about **80%** of the effect. This held in **5 of 5 seeds** (pre-registered); the mean gap is 0.08.
- The same contrast at **1B** is larger: joined +0.31 vs spaced +0.04 on average, a gap of +0.27 that is positive in **3 of 3 seeds** (pre-registered).
- Among untrained models with no code, the joined comma is the most compressing separator of all those tested.

**5. The mechanism sits in the first transformer blocks.**
- *Weight transplant:* copying only blocks 0–3 from a code-trained model into the untrained model gives 96–100% of the full effect. MLPs give 73–92%; attention gives 7–17%.
- *Activation patching:* the comma is read at its own position in block 0. By blocks 1–2 the information has moved into the queried number's digit positions, and it fades in later blocks (by block 3–5 in the 1B model, by block 9 in the 300M model).
- *Natural pretraining:* the same signature appears in public Pythia checkpoints from step 1k onward. The joined-comma prompt gives a lower β than the spaced prompt at every checkpoint with a stable fit.

---

## What is currently supported

| Claim | Status | Evidence |
|---|---|---|
| β is a stable, reproducible property of a model | **Supported** | ±0.015 across measurement seeds; 25 + 30 DataDecide models |
| Number frequency (α) causes compression | **Not supported** | correlation vanishes once code is controlled; no out-of-sample transfer; α change does not track β change in training |
| Rarely-seen-number count (R) predicts β | **Falsified** | predicted β ≈ 2–2.6 on Paloma, measured 0.8–1.0 |
| Co-occurrence / usage context / efficient coding predict β | **Not supported** | all pre-registered; nothing beyond code share |
| Code in training data causes less compression | **Supported (causal)** | matched recipes 12/15; continued pretraining, 3 seeds |
| The joined comma is the main causal feature | **Supported (pre-registered, 5/5 seeds at 300M)** | spacing removes ~80% of the effect |
| The same holds at 1B | **Supported (pre-registered, 3/3 seeds)** | gaps +0.13, +0.35, +0.32; mean +0.27 |
| A smooth dose-response in the share of joined commas | **Weak** | pre-registered rule passes (ρ = 0.25; E(0.75) > E(0.25)), but the effect saturates at 25% joined; not monotonic |
| It is the comma, not the number token | **Supported (planned, 5/5 seeds)** | semicolons before numbers (same number tokens as joined commas) give +0.002 |
| It is the comma, not exposure to a separator format | **Supported (planned E20, 3 seeds)** | semicolon code tested on semicolon prompts: +0.005; joined-comma code lowers compression on comma (+0.106), semicolon (+0.088) and spaced (+0.148) prompts |
| Code lowers compression only in comma-joined prompts | **No: all formats, most in comma-joined** | 25 recipes, code vs no code: joined comma 0.99 vs 0.49, spaced 1.23 vs 0.91, English 1.13 vs 0.95 |
| PC1 is a magnitude axis, not token count | **Supported** | equal-token letter strings \|ρ\| ≤ 0.04 vs numerals 0.79–0.95 |
| Magnitude is decodable in compressed models | **Yes** | a probe fit on the comma prompt reads log n almost linearly (β 0.96–1.00) in every model; code changes the dominant direction, not decodability |
| The comma effect is a thousands-group reading of 3-digit numbers | **Supported (exploratory, review W1)** | 3-digit bands sit at 0.85 of the way from 2- to 4-digit after a joined comma (log line 0.5), 0.64–0.67 after `;` or `, `. Joined-comma code moves them to 0.73 (5/5 seeds; 1B 0.73 → 0.58, 3/3) and code to 0.72; spaced commas and semicolons do not. Matched pairs 12/15. Without the 3-digit bands no layout effect remains |
| ...but it is not the whole story | **Open** | pretrained models with/without code do not differ on the next-digit test; `12 ,34` and tab also compress; resampled numbers shift the 2-/4-digit bands too |
| The effect lives in blocks 0–3, mostly MLPs | **Supported (2 seeds, 2 donors)** | transplant + activation patching |
| The comma gate exists in models outside our training | **Supported below 7B** | stable fixed-direction β: joined more compressed than comma + space in 11 of 11 models below 7B, 19 of 23 overall (p = 0.003); 9 of 9 Pythia checkpoints |
| The comma gate holds at 7–72B | **Weak** | 8 of 12 models (not significant), median effect +0.04 vs +0.16 below 7B; both Llama-3.1 models (8B, 70B) and OLMo-2 32B reverse it |
| The joined format hurts number behaviour | **Partly** | in all 8 large models above chance, comparing `max(a,b)` is worse than `max(a, b)`. Counting saturates at 1.0 at 7B+ and is uninformative there |
| Code-trained models count better | **Supported** | 9/9 matched DataDecide pairs; trained arms show the same direction |
| Compression is information loss | **Not supported (exploratory)** | probes still decode the number; it is geometry, not lost information |
| Numbers lie on a 1-D manifold / contain holes (circles, tori) | **Not supported** | no 1-D manifold detectable; no holes in any model |
| The log line is only digit length | **Partly** | digit-length jumps explain ~28% of the decade rise; compression also exists within one length |

---

## Scale of the evidence

| Model group | Count | Used for |
|---|---|---|
| DataDecide 1B recipes | 25 | β vs α, code share, all correlational tests |
| DataDecide matched pairs (5 sizes × 3 seeds × with/without code) | 30 | causal test of code |
| Our continued-pretraining runs (300M and 1B) | 66 | which part of code; seeds; dose; 1B |
| Public models (Pythia 160M–12B, Qwen2.5 0.5–72B, Llama 3.x 1–70B, OLMo / OLMo-2 1–32B, Gemma-2 9B, SmolLM2, GPT-2) | 24 | does the comma gate generalise (23 read with the fixed-direction β, 0.1–72B); behaviour |
| Pythia training checkpoints | 10 | does the gate appear in natural pretraining |
| Paloma baselines | 6 | out-of-sample test of frequency formulas |

---

## Limitations and open questions

1. **Scale.** The causal training runs stop at 1B (3 seeds). Above ~7B, PC1 β is not reliable, so
   large models are read with the fixed-direction β instead. On that measure the gate weakens at
   7–72B and reverses in the Llama-3.1 family. The behavioural signature (worse comparison in the
   joined format) does carry to 72B.
2. **Dose.** Joining 25% of the commas already gives most of the effect. The shape between 25% and
   100% is flat or slightly falling (2 seeds), so we can't claim a smooth dose-response.
3. **Prompt dependence.** No-code models are compressed mainly in dense, code-like number lists.
   In plain English the gap between code and no-code models is much smaller. The effect is about
   how numbers are read in code-like contexts, not a global change in the model's number sense.
4. **Behaviour.** The link between β and task accuracy is shown for counting in small models and for
   comparison in large ones. At 1B, counting is near ceiling in every arm (no difference between arms)
   and comparison is at chance, so the large β shift at 1B has no measured behavioural effect yet.
5. **Exploratory parts.** Patching, the separator and context sweeps, Pythia checkpoints and all
   models above 3B were not planned in advance.
6. **Plans.** Only the E20 plan has a commit timestamp before its results; the E16–E19 plans were first
   committed together with their results (details in `experiments/PLANS_AND_DEVIATIONS.md`).
7. **Unexplained arms.** Code with resampled numbers triples the effect with an unchanged layout; code
   whose numbers became names keeps half; semicolon code lowers compression on spaced prompts (+0.074).

### Next experiments that would most strengthen the claim
- Causal training at a scale where comparison is above chance (≥ 7B), or a behaviour task that is
  sensitive at 1B, to tie the β shift to behaviour.
- Why the Llama-3.1 family (and OLMo-2 32B) reverse the gate; untested.
- The dose curve with more seeds.

---

*Navigation of the code and data in this repository: [docs/repository_guide.md](docs/repository_guide.md).*
