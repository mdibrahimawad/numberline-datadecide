# Stage-1 (cross-family) data, controls and analysis code

Data from the earlier cross-family stage of the project (22 base models, 10 documented corpora), kept here
because the second ARR review asks about it. The DataDecide and comma results live in `../results/`.

| Review point | Where to look |
|---|---|
| W3: the stage-1 instrument (spaced copy prompts) and the cross-family alpha-beta association | `results_aaai/data` (per-model beta for all estimators), `results/corpus_alpha_full`, `results/corpus_alpha_extended`, `results/dataset_frequency_0_to_10000`, per-corpus integer counts (`results/{culturex,dolma_v1_5_sample,pile_uncopyrighted,redpajama_full_modal,refinedweb_full_modal,stack_v1_2}`) |
| W8: token-count-matched and letter controls | `results/manifold_geometry` (`all23_controls_*`, `letter_controls_*`, `*token_matched*`), `results/geometry/tokenization_controls`, `results_rebuttal/FINDINGS.md` (R4: letters with equal token length) |
| Inconsistent OLMo-3-32B values (Tables 10-11, Figures 15, 25) | `results_aaai/tables`, `results_aaai/data`, `results/manifold_geometry/dense_all_beta_rho_models*` |
| Figure 2 axis range; "models 1-11" captions | `results/paper_figures`, `results_aaai/figures` |
| DataDecide seeds and checkpoints from the AAAI rebuttal | `results_rebuttal/dd_seeds`, `results_rebuttal/dd_ckpt` |

Code: `src/` (stage-1 analysis scripts), `rebuttal/` (rebuttal GPU and CPU analyses), `results_aaai/code` (tables and figures).

Not included: `results/geometry/robust_pca` (3.2 GB of per-prompt PCA scores for the 22 models), the comparison-task
sweeps `results/number_comparison` (2.5 GB) and `results/comparison_motivation`; ask if you need them.
