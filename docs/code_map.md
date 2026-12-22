# Code map

Every tracked file and folder, which experiment it belongs to, and its status.
**Active** = used in the DataDecide work (E01–E07) and covered by tests or a recent run.
**Prior work** = from before the DataDecide phase (E00); kept working but not exercised
since. Experiment folders: `experiments/E##_*/README.md`.

## Layout

```
README.md            start here
docs/                project-wide documentation (this file, findings, infrastructure, …)
experiments/         one folder per experiment: README (summary) + DETAILS (full write-up)
configs/             DataDecide model list and recipe → training-file map
src/                 library + local CLIs (analysis, geometry probe, samplers)
modal_app/           Modal cloud entrypoints (E00–E04)
runpod_jobs/         RunPod runners (E04 last 11 recipes, E06)
utils/               small helpers used by src/ (prompts, regex, dataset streaming, MLflow)
tests/               offline tests (python -m pytest -q tests)
results/             committed outputs, one subfolder per experiment (see results/README.md)
reference/           the original paper's code, unchanged copies (read-only reference)
paper/               LaTeX appendix + figures from the prior-work write-up
```

Python packages (`src`, `modal_app`, `runpod_jobs`, `utils`) stay at the top level so
every documented `python -m …` / `modal run …` command and every import keeps working.

## configs/

| File | Purpose | Exp |
|---|---|---|
| `datadecide_models.json` | the 25 recipe slugs, model repo template `allenai/DataDecide-{recipe}-1B`, revision `step69369-seed-default` | all |
| `datadecide_data_map.json` | recipe → ordered list of training `.npy` files (duplicates kept) + constants; rebuilt by `python -m src.datadecide_sampling` | E03, E04 |
| `paloma/` | the 6 Paloma baseline training configs (OLMo commit 1f2f020) + `paloma_data_map.json` (files, seed, batch, steps) | E09 |

## src/ — active

| File | Purpose | Exp |
|---|---|---|
| `geometry.py` | the number-line probe: prompts, correct-output filter, hidden states, PCA/PLS, EV/ρ/β per layer | E00, E01 |
| `spacing_fit.py` | β estimators from group means (direct geometric fit, log fit) | E01 |
| `datadecide_sweep.py` | per-model protocol: layer selection on seeds 42–44 (√(EV·\|ρ\|)), frozen evaluation on 45–47; `select_joint_layer` | E01, E06 |
| `frozen_layer_evaluation.py` | evaluate a fixed layer on unseen prompt seeds | E01 |
| `sampling_validation.py` | α_MLE, bootstrap, sampling schemes vs full pass | E02 |
| `datadecide_sampling.py` | DataDecide training-order reproduction: data map, window sampler, chunk shuffle, seed membership | E03, E04 |
| `join_alpha_beta.py` | join α (exact, else window) with β → `results/datadecide/alpha_beta.*` | E05 |
| `confounder_analysis.py` | number density, code/math share, partial and within-family correlations | E05 |
| `decade_metrics.py` | data-side "β" from decade counts: infomax, power q, saturation K; also defines `FAMILY` | E05 |
| `beta_fine.py` | 10-group batched β, saves per-prompt PCA scores | E06 |
| `beta_fine_analysis.py` | fine β vs exact α / numbers seen → `results/beta_fine/fine_vs_data.csv` | E06 |
| `count_features.py` | 26 count-shape features incl. R (`F14_n_seen_lt_4000`) → `results/datadecide/count_features.csv` | E07 |
| `fixed_layer_beta.py` | β at every fixed layer + the frozen DataDecide lines for E09 → `results/beta_fine/{fixed_layer_beta.csv,frozen_lines.json}` | E06, E09 |
| `efficient_coding.py` | efficient-coding test at a fixed layer: β predicted from the counts with q = 1, ½, ⅓ (no fitting) vs measured β → `results/beta_fine/efficient_coding_L<layer>.csv` | E06 |
| `paloma_analysis.py` | E09 scoring exactly as pre-registered: validity checks, the 4 criteria, secondary analyses → `results/paloma_counts/{validity.csv,scores.json}` | E09 |
| `paloma_predictions.py` | E09: the β each frozen line predicts for the Paloma models, written before β is measured → `results/paloma_counts/predictions.{csv,json}` | E09 |

## src/ — prior work (E00)

| File | Purpose |
|---|---|
| `cli.py`, `multi_counter.py`, `number_analysis.py`, `pile_splitted_counter.py` | Stage 1: count integers in a corpus stream (The Pile), log to MLflow, frequency figures |
| `frequency_compare_analysis.py` | compare frequency tables across corpora (log-log fits, Zipf plots) |
| `geometry_cli.py`, `geometry_analysis.py`, `per_seed_geometry.py`, `heldout_geometry.py`, `joint_layer_selection_figure.py`, `normal_pca_layer_grid.py`, `all_models_layer_ci_figures.py` | Stage 2: run the probe locally with MLflow logging; layer-selection variants; figures |
| `robust_geometry.py`, `robust_geometry_analysis.py` | robust-PCA (Principal Component Pursuit) check |
| `manifold_geometry.py` | is the number trajectory straight or curved in full hidden space |
| `circuits.py`, `circuits_analysis.py` | Stage 3: attention-head / MLP attribution to the PC1 direction (TransformerLens) |
| `number_comparison*.py` (4 files) | "which is larger?" comparison probe, few-shot bootstrap, group-gap analysis, publication figures (`paper/appendix_number_comparison.tex`) |
| `motivation_bias.py`, `motivation_scale.py`, `comparison_motivation_analysis.py`, `family_comparison_motivation.py`, `domain_group_comparison_figure.py`, `candidate_screen_analysis.py` | motivation experiments relating number-line geometry to downstream numeric behaviour across model families |
| `alpha_beta_analysis.py`, `paper_figures.py`, `paper_magnitude.py` | earlier α–β analysis across public model families and paper figures |

## modal_app/

| File | Purpose | Exp | Status |
|---|---|---|---|
| `datadecide_app.py` | β sweep of the 25 DataDecide models on Modal GPUs | E01 | active |
| `sampling_validation_app.py` | sampling validation on SlimPajama / LLM-JP | E02 | active (LLM-JP part never run) |
| `datadecide_alpha_app.py` | `::validate`, `::sweep` (window α), `::exact_samples`, `::exact_all` (exact 100B α) | E03, E04 | active |
| `corpus_alpha_app.py` | **defines `_count_text` and `_fit_alpha`**, the counting rule used everywhere | all data-side | active (as a library) |
| `corpus_alpha_full_app.py` | full-pass counts of SlimPajama and LLM-JP (ground truth for E02) | E02 | prior work, results committed |
| `app.py`, `aggregate_local.py`, `dolma_app.py`, `redpajama_app.py`, `refinedweb_app.py`, `stack_app.py`, `pile_splitted_app.py` | Stage 1 corpus counts on Modal | E00 | prior work |
| `geometry_app.py`, `robust_geometry_app.py`, `manifold_geometry_app.py`, `circuits_app.py`, `natural_log_app.py`, `number_comparison_app.py`, `motivation_app.py`, `motivation_bias_app.py`, `paper_magnitude_app.py`, `run_paper_bins_manifold_all.sh` | Stage 2/3 and probes on Modal GPUs | E00 | prior work |
| `README.md` | the original Pile-sweep guide | E00 | |

## runpod_jobs/ (active)

| File | Purpose | Exp |
|---|---|---|
| `setup.sh {cpu,gpu}` | one-shot pod setup: tools, Python ≥ 3.10, venv in /workspace, pinned packages | E04, E06 |
| `exact_alpha.py` | exact 100B α on CPU pods: training order, HTTP range reads, decode, count; HF upload, claims, self-delete. `--data-map` for other suites (plain-HTTP files, own EOS / length) and split recipes (`part`, `membership_of`) shared by several pods | E04, E09 |
| `beta.py` | β of many models on one GPU pod (`--fine` = E06), prefetch, upload, self-delete | E06 (E01 protocol also possible) |
| `corpus_sample.py` | random sample of a public corpus sized to a training budget (146.8B tokens for Paloma): seeded file order per stratum, streamed json.gz / jsonl.zst / jsonl / parquet, big .jsonl split into 1 GB byte ranges, tokens estimated from every 50th document, fractional last file; HF upload, self-delete | E09 |
| `paloma_counts.sh <job> [check\|run]` | one command per pod for the 6 Paloma counts (5 × `corpus_sample`, Dolma = 8 parts of `exact_alpha`) | E09 |
| `paloma_beta.sh` | E09 β of the 6 Paloma models on one GPU pod in one command: setup, c4 pilot + `check_beta.py` sanity check, the rest, upload, self-delete | E09 |
| `check_beta.py` | passes a β result only if the model has a clear number line at layers 6-11 and a plausible β at layer 8 | E09 |
| `fetch_results.py` | download pod results from the private HF datasets to `results/` (`--kind paloma` also adds Dolma's 8 parts up) | E04, E06, E09 |
| `pod.py` | stop / terminate the current pod safely | E04, E06 |
| `agent.py` + `queue.json` (+ `queue_<pod>.json`) | long-running GPU pod agent (`--pod NAME` for several pods at once: own queue and `pod/status_NAME.json`, skips jobs finished on any pod): polls this branch every 2 min, runs the jobs listed in `queue.json` (up to `max_parallel`), uploads outputs and logs to the HF dataset `numberline-pod-results`, deletes the pod when idle 1 h / at max hours / on `shutdown` | E18 |
| `e18.py` | first single-job E18 runner (superseded by `agent.py`) | E18 |

## src/: topology of numbers (E10, E11)

Vectors live in `mdibrahimawad/topology_number_line` (`data/<model>_vectors/`, `data/e11_ckpt/`).

| File | Does |
|---|---|
| `topo_features.py` | Vietoris–Rips diagrams (H0/H1, `ripser`) and the 41 barcode features |
| `extract_number_vectors.py` | laptop extraction of the 10,000 number vectors for any HF model (`--check` = batched vs one-by-one) |
| `tokenizer_check.py` | do two tokenizers split all 9,000 four-digit numbers identically? |
| `e10_explore.py` | E10 stage A: matched frequency groups, tier test, classifier, per-number geometry, special numbers |
| `e10_confirm.py` | E10 B-A / F: the pre-registered tests P1–P5 |
| `e10_topology.py` | E10 C: depth profile, digit circle, years, RTD (`rtd`) |
| `e10_convergence.py` | E10 D / D2: RTD / shuffled RTD for every model pair and depth |
| `e10_graded.py`, `e10_graded_analysis.py`, `e10_figures.py` | E10 E: 3/5/10 frequency levels, dose-response, classifiers, SHAP, figures |
| `e10_explain_figures.py`, `e10_d2_figure.py` | explanatory figures for E10/E11 (`--only` picks one) and the per-depth RTD matrices |
| `e11_tier0.py` | E11 tier 0: hypotheses H1–H29 on existing vectors |
| `e11_tier1_laptop.py` | E11 tier 1 extraction (several prompts, random init, behaviour); `number_subset()` |
| `e11_checkpoints.py`, `e11_ckpt_analysis.py`, `e11_ckpt_figure.py` | E11 checkpoints: extraction (laptop), pre-registered analysis, figure |
| `e12_manifold.py`, `e12_report.py`, `e12_positive_control.py` | E12 1-D manifold tests (fakes, T1–T8), verdicts and figure, days/months positive control |
| `e16_cooccurrence.py`, `e16_sweep.py`, `e16_analysis.py` | E16: exact-byte decoding of training windows, number pairs within 20 tokens, 8 context types, code vs text; sweep over the E03 windows; robust β target and pre-registered tests |
| `e17_efficient_coding.py` | E17: efficient-coding β (q = 1, 1/2, 1/3) from exact counts vs robust β |
| `e18_stage_a.py` | E18 A1/A2: code vs no-code matched pairs across sizes/seeds/checkpoints, robust β, sign test, α per recipe |
| `e18_context_behaviour.py` | E18 A3/A4: β for a number in code vs text context; "which is larger" accuracy |
| `e18_stage_c.py` | E18 C: β with plain-English and arrow copy prompts and without the copy filter, A1 pairs + 25 recipes, α next to β |
| `e18_eq_context.py` | E18 D1: share of numbers next to `=` / `:` per recipe (code vs text), tests vs β |
| `e18_h1_count.py` | E18 H1: next-number continuation accuracy in `x=` vs prose format |
| `e18_p1_probe.py` | E18 P1: cross-validated read-out of log n from saved PCs (5 PCs vs PC1) |
| `e18_b2_analysis.py` | E18 B2 final analysis from committed runs: per-arm effect per seed, pre-registered verdict, α-vs-effect Spearman, seed bootstrap, 4 figures -> `results/e18/b2_final.json`, `results/e18/figures/` |
| `e18_s1_surprise.py` | E18 S1: start model's surprisal (bits) of every number in every Stage B arm, paired before/after tests, Spearman with the B2 effect, figure |
| `e18_stage_b.py` | E18 B: continued pretraining of the no-code 300M model on 10 equal-token data arms (data build from DataDecide windows, number transforms, synthetic text, training loop, β at 4 points with a no-copy-filter fallback, α of the data; `report` gives effects vs control and Δα) |
| `e11_shape_search.py`, `e11_shape_figure.py` | E11 shape search (discover / lock / test, resumable) and its figure |

## utils/

`prompts.py` (numeral / symbol prompt generators), `text.py` (digit regex), `dataset.py`
(HF streaming loader), `mlflow_utils.py` (MLflow helpers). Used by `src/geometry.py`
and the E00 counters.

## tests/

| File | Covers |
|---|---|
| `test_filter_correct.py` | correct-output filter with a fake model and a tiny random OLMo |
| `test_datadecide_smoke.py` | **online**: downloads `allenai/DataDecide-dolma1_7-60M`; fails without Hugging Face access |
| `test_sampling_validation.py` | α_MLE, sampling schemes on tiny fake parquet / jsonl.gz |
| `test_datadecide_sampling.py` | training-order reproduction on tiny fake `.npy` files |
| `test_runpod_exact_alpha.py` | the RunPod runner end to end with a fake HF (claims, crash/resume, upload, self-delete) |
| `test_decade_metrics.py` | decade metrics |
| `test_beta_fine.py` | 10-group β: bands, fits recover known β, batching = one-by-one, full run, R² blind spot |
| `test_count_features.py` | the locked definition of R and the count features |
| `test_fixed_layer_beta.py` | fixed-layer table, S/R definitions, frozen-line fit |
| `test_legacy_olmo_loading.py` | 2023-format OLMo checkpoints (Paloma) load their real weights; incomplete checkpoints are refused |
| `test_runpod_exact_alpha_http.py` | the exact counter on a recipe served over plain HTTP (Paloma Dolma: EOS 0, own length), and a recipe split into parts that add up to the unsplit count |
| `test_check_beta.py` | the pre-run check passes all 25 real DataDecide results and refuses a model without a number line |
| `test_paloma_predictions.py` | E09 predictions = frozen lines applied to the corpus summaries (checked by hand), extrapolation flags |
| `test_corpus_sample.py` | the random-sample counter on real files in every format over local HTTP: prefix + fractional last file, strata in proportion, corpus smaller than the budget, byte-range pieces count each line once |
| `test_runpod_beta.py` | the GPU runner end to end with a fake worker and fake HF (full repo ids -> slug file names, upload, self-delete) |
| `test_e18_b2_analysis.py` | E18 B2 verdict rule on both seeds, and a re-run that reproduces the committed verdicts and α test |
| `test_e18_s1_surprise.py` | E18 S1 numbers matched to the tokens that cover them, truncated numbers dropped, pairing by document and position |
| `test_e18_stage_b.py` | E18 B number transforms (names, resample, shuffle, no powers of two), synthetic arithmetic is correct, code-line detector, document split, empty-window skip, `text_eq`, evaluation fallback when the copy filter keeps nothing |
| `test_e16.py` | E16 byte decoding vs tokenizer, number regex, context rules, pair counting, PMI β on a planted line |
