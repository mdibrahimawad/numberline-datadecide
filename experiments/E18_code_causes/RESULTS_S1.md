# E18 S1: are the numbers that raised β the surprising ones? **No**

Pre-registration: [PREREG_S1.md](PREREG_S1.md) (written before any surprisal was computed). Code:
`src/e18_s1_surprise.py` (tests: `tests/test_e18_s1_surprise.py`). Data: `results/e18/s1/<arm>.npz` (every number:
document, position, value, digits, surprisal in bits), `results/e18/s1/<arm>.json`, `results/e18/s1_report.json`.
Run: 2026-12-22, CPU (4 cores), about 25 minutes. No training.

**Question.** Stage B2 suggested that β rises when the training data has numbers the model cannot guess from their
context. That was inferred from how the arms were built. S1 measures it: the Stage B start model (no-code 300M)
reads about 60k tokens of every arm, built exactly as for training seed 0, and we record how surprised it is by every
number (bits = −log2 p, summed over the number's tokens).

![Number surprise vs β effect](../../results/e18/figures/fig_s1_surprise.png)

*Left: each arm's number surprise relative to control (x) against its B2 effect on β (y). Right: the same numbers
before and after each change, paired by document and position.*

## Results

| Arm | β effect (B2) | Number surprise vs control (bits) | Numbers with 3+ digits | Rest of the text | Share of numbers that are 0 or 1 |
|---|---|---|---|---|---|
| code, numbers moved to random places | **+0.359** | +3.16 | +10.12 | −1.64 | 36% |
| code, no powers of 2 | +0.114 | −1.59 | −0.83 | −1.65 | 35% |
| code | +0.105 | **−1.94** | −0.84 | −1.65 | 34% |
| text, numbers shuffled | +0.082 | +4.51 | +6.82 | +0.03 | 8% |
| code, numbers removed | +0.057 | (no numbers) | | −1.50 | |
| text, numbers as `name=n` | +0.021 | +0.97 | +2.44 | +0.18 | 8% |
| counting sentences | +0.013 | −1.01 | +2.75 | −1.41 | 20% |
| math web text | +0.008 | −1.02 | +4.96 | −0.54 | 27% |
| arithmetic sentences | +0.007 | +1.40 | +6.64 | −1.55 | 29% |
| text with code's numbers | −0.030 | **+5.11** | +12.31 | +0.04 | 35% |

Control: 871 numbers, 6.15 bits per number (7.26 for 3+ digits), 4.13 bits per other token.

## Pre-registered tests

| Test | Rule | Result | Verdict |
|---|---|---|---|
| 1. Manipulation check: moving numbers makes them more surprising | paired mean > 0, Wilcoxon p < 0.01, for code→random places and text→shuffled | +5.10 bits (79% of 688 numbers more surprising), +4.51 bits (72% of 871); p < 10⁻⁶ both | **passes** |
| 2. Primary: number surprise predicts the β effect across arms | Spearman ρ ≥ 0.6 supported, ≤ 0.2 against (9 arms with numbers) | ρ = **−0.33** (p = 0.38); per token −0.20; 3+ digits only −0.35 | **against** |
| 3. text_codemix puzzle: its numbers are less surprising than shuffled text's | ΔS(codemix) < ΔS(shuffle) | +5.11 vs +4.51: more surprising, not less | **fails** |

## Reading

- **The changes did what they were built to do.** Moving numbers to random places, in code or in text, made them
  much more surprising to the model (test 1).
- **But surprise does not explain β.** Normal code raises β while its numbers are *less* surprising than normal
  text's (−1.9 bits: code has many 0s, 1s and repeated values). Text with code's numbers is the most surprising arm
  of all (+5.1 bits) and does nothing. Arithmetic sentences are more surprising than control and do nothing.
- **So the "unpredictable numbers" account from B2 is not supported** as a general mechanism. Within one source it
  still holds (code → code with random placement: more surprise, more β), but across sources it fails, and the
  text_codemix puzzle stays open: shuffled text and text with code's numbers are equally surprising, yet one raises
  β and the other does not.
- **What stands from B2 is unchanged:** code causes the effect; it is not α; code's layout gives about half; random
  placement of code's numbers amplifies it; shuffling a text's own numbers also raises β. What is now open is *why*
  the last two work.
- **An exploratory check (not pre-registered)** found no simple alternative either: the share of numbers that
  repeat a value seen earlier in the same document (text_shuffle 0.26, text_codemix 0.28) and the share of numbers
  ≥ 100 (0.34 vs 0.18) do not order the arms by effect.

## Ideas this leaves (untested)

- The difference between text_shuffle and text_codemix: shuffled text keeps each document's *own* numbers
  (their sizes match the document; years stay 4-digit somewhere in the text), while codemix brings in numbers from
  outside. Learning that numbers must be fetched from the rest of the document, rather than guessed, may be what
  matters, which is close to what the β prompt asks (copy a number just seen).
- Surprise of the start model is the pressure at the start of training only; what the model learns from it may
  depend on whether the surprise can be reduced by learning (shuffled numbers can be partly recovered from the
  document; random draws from a pool cannot).

## Limits

- 9 arms; ρ = −0.33 is not significant either way, but the pre-registered rule (ρ ≤ 0.2) puts it on the "against"
  side, and the two clearest cases (code, text_codemix) point the wrong way on their own.
- About 60k tokens per arm: 688 numbers for the code arms, 871 for the text arms (17k for synthetic). The paired
  tests are very clear; the arm means are less precise.
- One model (the start model). Surprise was not tracked during training.
