# Experiments

For the submission use the [ACL claim guide](../README.md) and [validated methods](acl_validation/README.md). The IDs below reflect the original study names. E10 and E11 were reused on different branches, so cite the full study name.

## Additional studies on this branch

| Study | Role |
|---|---|
| [E10 exclusion audit](E10_exclusion_audit/README.md) | Exploratory checks on the old three-gap measure |
| [E10 memorization topology](E10_memorization_topology/README.md) | Separate pipeline, no GPU result reported |
| [E11 frequency on probed numbers](E11_alpha_probed_numbers/README.md) | Alternate historical α definition |
| [E15 length mechanism](E15_length_mechanism/README.md) | Tokenization controls and [outputs](../results/e15/) |
| [E19 formatting and mechanism](E18_code_causes/PREREG_E19.md) | Plan filed under E18, [outputs](../results/e19/) and [continuation records](../results/e18/b/) |
| [Truth topology](../truth_topology/REPORT.md) | Separate pilot |
| [Public prefix test](acl_validation/PARSING.md) and [controls](acl_validation/EXTRA_CONTROLS.md) | [Both completed and checked](../results/acl_validation/runpod/) |
| [Semantic](acl_validation/SEMANTIC.md) and [source intervention](acl_validation/SOURCE.md) | [Semantic controls failed](../results/acl_validation/semantic/). [HPC source comparison](../results/acl_validation/sources/) complete and inconclusive. |

## Original project catalog

Each folder has a `README.md` (one-page summary: question, method, how to run, headline
result, status). Most also have a `DETAILS.md` (full write-up: design decisions, every
number, problems met). Code lives in the shared packages (`src/`, `modal_app/`,
`runpod_jobs/`); outputs live in `results/` (see `results/README.md`).

| ID | Experiment | Question | Status | Headline |
|---|---|---|---|---|
| [E00](E00_prior_work/) | Prior work | Number frequencies in corpora; number-line geometry in public LLMs | done (before this phase) | the probe and counting code everything else builds on |
| [E01](E01_datadecide_beta_paper_protocol/) | β of the 25 DataDecide models, paper protocol | How compressed is each model's number line? | done | β = 0.62–1.36; every model has a clear line (ρ ≥ 0.90) |
| [E02](E02_sampling_validation/) | Sampling validation | Does a random sample give the full-corpus α? | done (SlimPajama); LLM-JP part not run | α_MLE: yes from 10M tokens. α_OLS: biased below ~1B |
| [E03](E03_datadecide_training_sampling/) | DataDecide training data + window α | How did DataDecide sample data? A cheap α for all 25 | done | training order reproduced; window α_MLE ≈ exact (±0.001) |
| [E04](E04_exact_100b_alpha/) | Exact 100B training-stream α | α of exactly the tokens each model saw | done (25/25) | 100B sample = full recipe; the seed doesn't matter |
| [E05](E05_alpha_vs_beta/) | α vs β | Does training-data α predict model β? | done | α_OLS r = +0.56 (p = 0.003), but Dolma-driven and fails within families |
| [E06](E06_fine_beta/) | Fine β (10 groups) | A more precise, reproducible β | done | seed noise ±0.015; same-layer α link r = 0.63; layer choice fragile |
| [E07](E07_count_features_rarely_seen/) | Count features and R | What in the counts explains β beyond α? | done (exploratory) | R = #numbers seen < 4000 times: ρ = −0.73, absorbs α (paper-protocol β only; at a fixed layer α ≈ R; **R falsified out of sample in E09**) |
| [E08](E08_checkpoint_test/) | Checkpoint test | Does β follow R during training, with α fixed? | **planned; predictions pre-registered** | — |
| [E09](E09_paloma_out_of_sample/) | Paloma out-of-sample test | Do formulas frozen on DataDecide predict β of 6 new models? | **done** | no formula transfers; α closest (MAE 0.19), S overpredicts, R falsified; only 3 models valid at layer 8 |
| [E10](E10_frequency_topology/) | Frequency and topology of single numbers | Do frequent numbers get a different shape than equally large rare ones? | **done (stages A–F, D2)** | frequent numbers slightly more spread out in all 7 models, mainly vector length (F); special numbers isolated; H1 no effect; same tokenizer → same late-layer topology (D, D2, pre-registered) |
| [E11](E11_topology_hypotheses/) | Topology hypotheses, checkpoints, shape search | What shape do numbers take, how does it form in training, what is general? | **done (tier 0, checkpoints, shape search); tier 1 not run** | no holes; last-digit → value organisation with depth; number line appears abruptly with the copy skill (pre-registered) and keeps reorganising; shape search finds only the last-digit code |
| [E12](E12_one_dimensional_manifold/) | 1-D manifold test | Do number hidden states lie on a 1-D manifold? | **done (pre-registered)** | no 1-D manifold detectable (no power at real noise); not reducible to smoothness; digit-additive distances; periodic residuals; positive control failed |
| [E14](E14_length_vs_log/) | Length vs log | Is the log number line just digit length (Prof. Hilal's one-hot argument)? | **done (pre-registered)** | partly: length jump ≈ 28 % of the decade rise in β models; log compression also inside a length; Qwen copy reading is a length staircase |
| [E16](E16_number_cooccurrence/) | How numbers appear | Do number co-occurrence and usage context (not counts) predict β? | **done (pre-registered)** | not supported: only code markers (index/comparison share) track β; with code controlled or in the 18 no-code recipes, no better than shuffled β |
| [E17](E17_efficient_coding_robust_beta/) | Efficient coding vs robust β | Does the β predicted from training counts (efficient coding) match robust β? | **done (pre-registered)** | not supported: r ≈ 0.75 over 25 (q = 1/2) but 0.01 with code share controlled, −0.06 in the 18 no-code recipes |
| [E18](E18_code_causes/) | Does code cause less compression? | Same recipe with vs without code; which property of code? | **Done (all stages pre-registered)** | removing code lowers β in 12/15 matched pairs (p = 0.018, 3/3 seeds at 300M and 1B); gap not a prompt-selection artefact (14/15 without copy filter) but mostly tied to the `n=` format: no-code models are near-linear in plain English (C: MIXED, 11/15); training (B): code raises β (+0.11, 2 seeds), not via α; code layout ≈ half, random numbers in code 3.4×, text with shuffled numbers also works ([SUMMARY](E18_code_causes/SUMMARY.md)) |

## Dependencies between experiments

```
E00 (counting rule, probe code)
 ├─ E01  β (paper protocol) ─────────────┐
 ├─ E02  sampling validation              │
 │   └─ E03  training-data reproduction   │
 │        └─ E04  exact 100B α ───────────┼─ E05  α vs β ─┐
 └──────────────── E06  fine β ───────────┘               ├─ E07  count features, R ─ E08 checkpoint test (planned)
                                                          │
```
