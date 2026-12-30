# AAAI results bundle

This directory contains publication-ready outputs for the 22 models with all
five direct-fit experiments complete.

- `figures/{pdf,png}/layer_profiles/`: raw-layer EV, rho, and beta profiles.
- `figures/{pdf,png}/normalized_depth/`: normalized-depth EV and rho profiles.
- `figures/{pdf,png}/pca_scatter/`: pooled held-out PCA projections.
- `figures/{pdf,png}/manifold_3d/`: pooled held-out PC1--PC3 manifolds.
- `figures/{pdf,png}/tokenization/`: numeral token-length distributions.
- `figures/{pdf,png}/{corpus_frequency,round_numbers}/`: corpus diagnostics.
- `figures/{pdf,png}/alpha_beta/`: control- and fit-filtered alpha-beta relation.
- `figures/{pdf,png}/estimator_comparison/`: raw- and log-space spacing fits.
- `tables/`: complete five-experiment LaTeX table and rendered PDF.
- `tables/normalized_depth_rank_tables_document.pdf`: early/middle/late counts
  for the three highest-ranked joint-Q, EV, and rho layers.
- `tables/pca_explained_variance_pc1_pc1_3_document.pdf`: PC1 and cumulative
  PC1--PC3 explained variance at the frozen layer.
- `data/`: CSV data behind the figures and table, plus the full-pass
  SlimPajama-627B count result and its source archive.
- `code/build_results.py`: single reproducible build script for all outputs.

Layer-wise confidence bands are pointwise 95% Student-t intervals over
selection seeds 42-44. Best-layer table values use the frozen layer and
held-out seeds 45-47. PCA scatters pool seeds 45-47. Token distributions are
exact over the 40 targets in each group and therefore report mean +/- SD, not
sampling confidence intervals. Corpus plots use the complete saved count
results for each analyzed corpus configuration.

The alpha-beta plot retains models with numeric |rho| >= 0.85, numeric
EV >= 0.30, numeric-minus-control |rho| >= 0.10, and median held-out
R_beta^2 > 0.20. It contains no leave-one-corpus-out panel.

Build:

```bash
python3 results_aaai/code/build_results.py
cd results_aaai/tables
tectonic all_models_five_experiments_document.tex
```



d = {d_1...d_3}
i= {1,3}

log beta = cov(i, d)/var(i)

log beta = sum(i-i_mean)(d-d_mean)–
