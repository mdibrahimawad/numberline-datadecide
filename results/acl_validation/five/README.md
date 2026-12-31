# Five follow-ups on fixed checkpoints

[Design and decision rules](../../../experiments/acl_validation/FIVE.md) · [Full estimates](report.json) · [Run summary](summary.txt) · [Replay](../../../experiments/acl_validation/FOLLOWUPS.md)

## 1. Does changing the preceding digit matter most before three digits?

The prediction failed at both sizes. For each suffix width, measure the shift in decoded log magnitude when the preceding digit changes from 1 to 9. Subtract the semicolon shift from the comma shift, then subtract the full recipe result from the reduced recipe result to obtain R. Intervals are paired prompt bootstraps, conditional on the four models.

| Size | R(3) [95% interval] | R(3) − R(2) | R(3) − R(4) |
|---|---|---|---|
| 300M | +.0067 [−.0012, +.0147] | −.0403 [−.0506, −.0299] | −.0296 [−.0390, −.0203] |
| 1B | +.0852 [+.0766, +.0937] | −.0467 [−.0543, −.0392] | +.0705 [+.0612, +.0800] |

The three-digit contrast fell below the two-digit contrast at both sizes. Some two-digit calibration cells also failed. Interpret this as a failed prediction on this readout. The earlier [boundary experiment](../runpod/) varied prefix **width**. This test varied prefix **value** at fixed width. The two estimates answer different questions.

## 2 and 4. Calibration and activation patching

All four seven-layer averages passed the three-digit control on explicit fields. The patch used layer 11 alone. The [layer-specific recheck](../audits/review.json) is essential to interpreting the original positive bidirectional flag.

| Model | Layer 11 held-out R² range | Positive cells | Both swap directions passed |
|---|---:|---:|---|
| 300M reduced | .833 to .876 | 4/4 | Yes |
| 300M full | .649 to .782 | 4/4 | Yes |
| 1B reduced | −1.771 to −.846 | 0/4 | Yes |
| 1B full | −.138 to .237 | 2/4 | Yes |

Restoring early digit states after a separator swap moved the final state closer to its original position on average in all eight directions by checkpoint. The sign survived dropping each prompt group. This supports a route through digit states. Magnitude interpretation fails calibration at 1B. Restoration sometimes crossed the original baseline, so a percentage mediated would be misleading.

## 3 and 5. Can we tell which number the model uses?

Reconstruction compared full continuations. Only 1.6–8.6% of items passed both opposed cues across the eight model-by-template cells. State transfer scored the candidate starts after moving a state to an unrelated receiver. On plain whole-number controls the receiver chose the expected start on 1.9–33.3% of items. Both studies failed their respective controls at both sizes. Withhold the semantic contrasts. The earlier [Yes/No task](../semantic/) failed its own controls too.

Each checkpoint directory contains the original compressed predictions, decoder coefficients and patch measurements. The original completion records also list hashes of raw acquisition files retained on the worker. Those full per-layer training states were absent from the supplied export. Replay starts with saved scores. See [provenance](provenance.json) for the original archive and member hashes.
