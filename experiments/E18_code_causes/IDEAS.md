# E18 idea bank: more ways to find what in the data sets β (2026-12-21)

The starting point is what E16–E18 found:
- Removing code lowers robust β (A1, 14/15 pairs with identical prompts).
- The gap lives mostly in the `n=` copy format: no-code models are near-linear in plain English (Stage C).
- Counts, α, co-occurrence and efficient coding add nothing beyond code share (E16, E17).

Each idea below says where it comes from, what it would show, its cost, and its status.
"Run" = queued or done; "Next" = worth doing after the current batch; "Later" = only if needed.

## 1. Format and context (the Stage C lead)
Several lines of work show that a model's internal geometry depends on the surrounding format and task
framing. Examples are the "language models represent space and time" probing line, and studies of in-context
learning sensitivity to prompt templates.

| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| F1 | C3: `5 = 5,` (spaces), `5=5⏎`, `5:5,`, `5 equals 5.` | which part of the format (the `=` sign, missing spaces, comma list) triggers compression | 2–3 GPU h | **Done**: dense symbol lists without spaces, not `=` ([RESULTS_C3.md](RESULTS_C3.md)) |
| F2 | number in a JSON / CSV / table row (`"a": 5`, `5,5`), Markdown table, LaTeX `$x=5$` | is it "structured data" in general? | 2 GPU h | **Done**: LaTeX small gap, JSON/CSV none ([RESULTS_C4.md](RESULTS_C4.md)) |
| F3 | in-context switch: 20 lines of Python before the `n=` prompt vs 20 lines of prose | can the no-code model be put into "code mode" by context alone? | 1 GPU h | **Done**: Python context +0.1 for no-code (9/9); prose context lowers both ([RESULTS_C4.md](RESULTS_C4.md)) |
| F4 | β of the *same* hidden states read at the `=` token vs at the number's last token | where in the prompt the compression happens | 0.5 GPU h | Next |

## 2. Information, not just shape (probing literature)
Work on linear probes for numeric properties (e.g. "monotonic representation of numeric properties"), on
Fourier/periodic number features, and on "helix" representations for addition suggests asking: is
compression a loss of information, or only a curved but complete code?

| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| P1 | from the saved top-5 PCs: how well can log10 n be read out linearly (R²)? Code vs no-code, `eq` vs prose | compression with no information loss = different geometry, same knowledge | free (saved npz) | **Done**: same information, less on the main axis (15/15), only in `=` ([RESULTS_P1.md](RESULTS_P1.md)) |
| P2 | full hidden states: ridge probe for n and log n, all layers; periodic (mod 10, mod 100) features | do code models carry more digit-periodic structure? | 2 GPU h | Next |
| P3 | intrinsic dimension of the number manifold per format | is the `=`-format line squeezed into fewer dimensions? | from P2 data | Later |

## 3. Data attribution and data-side counting
Inspired by work that links pretraining term frequencies to few-shot accuracy, by corpus-analysis tools
(e.g. "What's in my big data", n-gram indexes over training sets), and by influence-function studies.

| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| D1 | share of numbers next to `=` in each recipe's training data, vs β, in the 18 no-code recipes | is exposure to the `n=` format the hidden variable? | CPU, here | **Done**: ρ = 0.41 (p = 0.046) in 18 no-code recipes; too small to explain code ([RESULTS_D1.md](RESULTS_D1.md)) |
| D2 | exact `c=c,` copy-list n-grams (digit=same digit) in training data | does seeing "copy lists" matter? | CPU | Next |
| D3 | per-number `=`-exposure: for each n, count "=n" in the data; are numbers seen more often after `=` placed more linearly? (within-model, per-number test, like E10) | a dose test inside one model, no recipe confound | CPU + saved npz | Next |
| D4 | gradient-similarity attribution: which training documents most move the `n=` hidden state (small-scale TracIn on the 300M model) | which documents cause it | 5–10 GPU h | Later |

## 4. Causal training (data-mixture studies)
Inspired by controlled data-mixture work: studies of whether code helps reasoning when added at different
stages, data-mixing laws, DoReMi / RegMix-style proxy-model mixtures, and synthetic-data "physics of
language models" designs.

| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| B1 | pilot: control vs code (continued pretraining, 300M) | can adding code raise β at all? | 6 GPU h | **Run** (code arms queued) |
| B2 | 9 more arms (code w/o numbers, randomised numbers, text with code's numbers, English operations, counting, math, no special constants, shuffled numbers, **text written as x=n**) | which property | ~45 GPU h | after B1 GO |
| B3 | dose: code at 1/9, 1/3, 2/3 of the tokens | dose–response, like data-mixing laws | 9 GPU h | Next |
| B4 | the reverse: continue the **code** model on no-code text only | is the effect undone (forgetting)? | 3 GPU h | Next |
| B5 | when in training: add code only early vs only late (two-stage schedule) | is there a critical period? | 6 GPU h | Later |
| B6 | tiny from-scratch models (20–60M) on synthetic languages: numbers only in `k=v` lists vs only in sentences | cleanest causal test, full control | 10 GPU h | Later |

## 5. Natural experiments inside DataDecide (no training)
| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| N1 | dose–response across the DCLM/Dolma mixes (25/50/75 %) and the FineWeb/DCLM quality-filter families | β vs code share within one family | free | Next (data in hand) |
| N2 | difference-in-differences over checkpoints (as in causal memorisation-profile studies): β(code) − β(no-code) at matched steps, all 5 sizes | when the gap opens, at every size | 3 GPU h | Next |
| N3 | other model families with and without code: Pythia (Pile has GitHub) vs a text-only family; OLMo checkpoints | does it hold outside DataDecide? | 3 GPU h | Later (paper is DataDecide-only) |

## 6. Behaviour (does β matter?)
A4 failed because 1B models answer "which is larger" at chance. Easier tasks:
| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| H1 | next-number continuation: "x=4997, x=4998, x=" (and in prose); accuracy and log-prob | does the `=` compression hurt counting in that format? | 1 GPU h | **Done**: code better 9/9 in both formats; not format-specific ([RESULTS_H1.md](RESULTS_H1.md)) |
| H2 | approximate copying error: how far off are wrong copies (|log error|) per band and format | compression → larger errors for big numbers | free (copy-filter logs) | Next |

## 7. Semantics of numbers ("what kind of number")
Text numbers are years, prices and counts; code numbers are indices, sizes and flags.
| # | Idea | Shows | Cost | Status |
|---|---|---|---|---|
| S1 | β from prompts using only years (1900–2100) vs only counts, per format | is compression tied to number kinds? | 1 GPU h | Next |
| S2 | arm 9 (shuffled numbers in text) in B2 | kinds broken, frequency kept | in B2 | Run with B2 |

## Order
1. Now: D1 (CPU, here), P1 (free), pre-register C3 + D1 + arm 10, and queue C3 with the B pilot.
2. After the pod batch: F2, F3, F4, P2, D2, D3, H1, H2, S1 as one inference batch (~8 GPU h, ~$18). B2/B3/B4
   if B1 says GO.
