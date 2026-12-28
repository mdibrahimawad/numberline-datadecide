# E16 results (all numbers from `results/e16/tests.json`)

β target: inside-length bands, mean of layers 5–11, median of seeds 45–47. Range 0.37–1.31, median 0.52.

## Family-wise chance baseline (1,000 shuffles of β, best |r| over the 22 confirmatory metrics)

| Test | Observed best \|r\| | Shuffled 95th pct | Family-wise p |
|---|---|---|---|
| r_all | 0.74 | 0.57 | 0.001 |
| r_within_family | 0.75 | 0.63 | 0.006 |
| r_partial_code | 0.36 | 0.58 | 0.498 |
| r_zero_code | 0.28 | 0.62 | 0.834 |
| any | 0.75 | 0.67 | 0.009 |

## Primary tests (18 zero-code recipes, one-sided, each at p < 0.025)

| Metric | r | p | passes |
|---|---|---|---|
| all:pmi_beta | -0.02 | 0.518 | False |
| all:pmi_beta_noyear | +0.13 | 0.307 | False |

## Every confirmatory metric (PMI betas as log10)

| Metric | r (25) | Spearman (25) | within family | partial on code share | zero-code (18) | LOFO RMSE / mean-only |
|---|---|---|---|---|---|---|
| all:share_index | +0.74 | +0.62 | +0.75 | +0.13 | +0.18 | 0.84 |
| all:share_comparison | +0.56 | +0.31 | +0.62 | -0.11 | -0.10 | 1.01 |
| all:pmi_beta | +0.53 | +0.25 | +0.46 | -0.20 | -0.02 | 1.09 |
| all:share_arithmetic | +0.49 | +0.45 | +0.27 | +0.07 | +0.24 | 1.00 |
| all:closeness | -0.41 | -0.42 | -0.32 | -0.12 | -0.18 | 1.02 |
| all:same_cross | +0.34 | +0.40 | +0.33 | +0.13 | +0.20 | 1.05 |
| text:share_arithmetic | +0.30 | +0.35 | +0.08 | +0.07 | +0.24 | 1.06 |
| all:share_range | -0.29 | -0.32 | -0.13 | -0.06 | +0.00 | 1.05 |
| all:share_money_unit | -0.23 | -0.19 | -0.40 | -0.19 | -0.28 | 1.28 |
| all:share_plain | +0.22 | +0.15 | +0.35 | +0.16 | +0.22 | 1.11 |
| all:pmi_beta_noyear | +0.20 | +0.25 | +0.23 | +0.08 | +0.13 | 1.17 |
| text:pmi_beta_noyear | -0.18 | -0.06 | -0.02 | -0.04 | +0.13 | 1.01 |
| all:share_date_year | -0.17 | -0.32 | -0.25 | -0.05 | -0.12 | 1.22 |
| text:share_index | +0.17 | +0.34 | +0.30 | +0.11 | +0.18 | 1.56 |
| text:closeness | -0.16 | -0.30 | -0.20 | -0.14 | -0.18 | 1.04 |
| text:share_range | -0.14 | -0.23 | -0.00 | -0.07 | +0.00 | 1.04 |
| text:same_cross | +0.12 | +0.27 | +0.21 | +0.12 | +0.20 | 1.04 |
| text:share_comparison | +0.05 | +0.02 | +0.21 | -0.14 | -0.10 | 1.09 |
| text:pmi_beta | +0.05 | +0.01 | -0.00 | -0.36 | -0.02 | 1.04 |
| text:share_date_year | +0.02 | -0.16 | -0.12 | -0.04 | -0.12 | 1.07 |
| text:share_money_unit | +0.02 | -0.11 | -0.13 | -0.19 | -0.28 | 1.29 |
| text:share_plain | -0.01 | -0.00 | +0.14 | +0.16 | +0.22 | 1.10 |

## Code-only metrics (descriptive, 7 code recipes)

| Metric | r | Spearman |
|---|---|---|
| code:closeness | +0.58 | +0.16 |
| code:same_cross | -0.60 | -0.18 |
| code:pmi_beta | +0.09 | +0.07 |
| code:pmi_beta_noyear | -0.52 | -0.36 |
| code:share_comparison | -0.29 | -0.07 |
| code:share_arithmetic | +0.36 | +0.14 |
| code:share_range | -0.54 | -0.21 |
| code:share_index | -0.34 | -0.14 |
| code:share_date_year | +0.69 | +0.32 |
| code:share_money_unit | -0.19 | -0.25 |
| code:share_plain | -0.63 | -0.43 |
