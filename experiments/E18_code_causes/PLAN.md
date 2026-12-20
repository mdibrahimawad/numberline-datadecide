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

## Stage B (training, GPU)
Continue training a no-code model (or train small models from scratch if A1 shows the effect there) on
equal-token arms: control, real code, code with numbers replaced by names, code with numbers shuffled,
text with code's number mix, plain-English operations, counting lists, math only, code without special
constants. Pilot first: control vs real code.
