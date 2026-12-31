# Ten tasks and two checks on the original prompts

[Protocol](../../../experiments/acl_validation/TEN.md) · [Full results](report.json) · [All 40 decisions](summary.txt) · [Reproduction](../../../experiments/acl_validation/FOLLOWUPS.md)

**No task met the full replication rule.** Only counting passed both plain controls on all four models. Metres to kilometres passed at 1B full only. The other eight tasks failed at least one plain control on every checkpoint. The study recorded all 40 task-by-model screens, scoring ambiguous variants for five eligible cells. A skipped test cannot tell us which reading a model prefers.

## Counting

If the input is 1,482, one possible next answer is 1483 and another is 483. We also scored two foils. These are strict preferences among four complete continuations. The table counts whole-derived wins out of 240. Each model is evaluated on the same blocks.

| Model | Spaced | Semicolon | Joined | Joined suffix wins | Other joined wins | Direct suffix → whole / reverse, spacing removed |
|---|---:|---:|---:|---:|---:|---:|
| 300M reduced | 1 | 44 | 66 | 157 | 17 | 65 / 0 |
| 300M full | 0 | 2 | 25 | 214 | 1 | 25 / 0 |
| 1B reduced | 0 | 55 | 87 | 138 | 15 | 87 / 0 |
| 1B full | 0 | 33 | 37 | 203 | 0 | 37 / 0 |

Removing the space increased whole-derived wins, but the suffix remained the most frequent winner in all four cells. The combined probability of all four joined candidates averaged only 0.5–7.7% across checkpoints. The table describes conditional rankings. It cannot be read as free-generation accuracy.

The exploratory reduced-minus-full difference in net direct switches was +16.7 percentage points at 300M [12.1, 21.7] and +20.8 at 1B [15.8, 25.8]. Replacing the spaced reference with semicolon gave −0.4 [−5.0, 4.2] and +11.7 [6.3, 17.1]. The choice of comparison matters. These are descriptive paired 95% intervals. Neither direction met all majority, gain and switch criteria. Holm-adjusted p values for the joint claims are 1, including the preset values for ineligible claims.

## Plain controls

Each entry gives whole / suffix wins out of 240. Both must reach 168. The separate [development choices](selection.json) used 24 practice items. Development data never contribute to these counts.

| Task | 300M reduced | 300M full | 1B reduced | 1B full |
|---|---:|---:|---:|---:|
| Counting | 234 / 240 | 240 / 240 | 240 / 240 | 240 / 240 |
| Change | 48 / 26 | 50 / 80 | 67 / 11 | 60 / 49 |
| Doubling | 32 / 206 | 24 / 195 | 77 / 240 | 90 / 237 |
| Metres | 42 / 206 | 40 / 237 | 137 / 236 | 170 / 239 |
| English words | 1 / 236 | 6 / 231 | 100 / 240 | 146 / 240 |
| Roman numerals | 6 / 164 | 10 / 144 | 22 / 148 | 27 / 47 |
| Duration | 46 / 99 | 42 / 106 | 66 / 188 | 68 / 218 |
| Modulo seven | 59 / 52 | 40 / 101 | 51 / 63 | 48 / 64 |
| Sorted insertion | 45 / 85 | 40 / 101 | 52 / 71 | 54 / 74 |
| Random lookup | 64 / 63 | 82 / 69 | 84 / 81 | 109 / 101 |

The sole eligible metres cell produced 217 whole wins joined, 236 spaced and 231 with semicolon. There was no cross-size replication.

## B1. Free completion on 800 historical joined prompts

| Model | Controls | Whole digits | Suffix | Grouped echo | Other |
|---|---|---:|---:|---:|---:|
| 300M reduced | Failed | 0 | 6 | 446 | 348 |
| 300M full | Passed | 1 | 659 | 29 | 111 |
| 1B reduced | Passed | 5 | 675 | 92 | 28 |
| 1B full | Passed | 0 | 793 | 6 | 1 |

The three eligible models copied the suffix on 82.4–99.1% of joined trials. A grouped echo could start a list. Counting it as a whole would still leave the suffix dominant in each eligible model. Results refer to the first emitted integer in these copying prompts. The failed 300M reduced control prevents a four-checkpoint conclusion.

## B2. State matching

All positive controls passed. No model met the full bidirectional retrieval criterion. In particular, the joined-minus-semicolon suffix retrieval interval included zero on every checkpoint. The analysis treats 95 distinct suffixes as clusters and measures correspondence with strings. Neither B1 nor B2 establishes a unique interpretation of the hidden state.

[Original hashes](provenance.json) cover all four NPZ files. The [parts](parts/) are lossless byte slices. The replay command joins and verifies them automatically. Raw output tokens, decoded text, layer-eight states, score arrays and skipped-cell masks are retained.
