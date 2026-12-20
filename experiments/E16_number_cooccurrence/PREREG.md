# E16 pre-registration: does HOW numbers appear (not how often) drive β?

Status: **frozen before any metric was correlated with β** (the commit that adds this line). The counts for all
25 recipes were made before freezing (`results/e16/counts/`); β was not loaded or computed before freezing.
Before freezing, the following were done and nothing else: (i) the context rules were checked by eye on
example occurrences from 6 code windows (dolma1_7) and 3 text windows (c4) and two rules were fixed
(negative numbers were "arithmetic"; `$` inside identifiers was "money"); (ii) a speed pilot
(c4 and dolma1_7, then c4, dolma1_7, falcon, dclm-baseline; 200 windows each) measured throughput
and showed the year problem in §4a. β was not loaded or computed
for any of this. Code: `src/e16_cooccurrence.py` (counting), `src/e16_sweep.py` (runner),
`src/e16_analysis.py` (metrics, target, tests), `tests/test_e16.py`.

## 1. Why
Count features (E07: totals, decade shares, slopes, …) add nothing once code share is controlled.
E16 asks whether the *way* numbers appear (what they co-occur with, what they are used for) predicts
β, especially among the 18 recipes with zero code share, where code share cannot explain anything.

## 2. Data
- **Corpus sample.** The exact E03 windows: for each of the 25 recipes, the 4,000 windows of 262,144
  tokens in `results/corpus_alpha_datadecide/<recipe>/windows.json` (~1.05B tokens per recipe; every
  token of the recipe's training stream has the same chance of being covered). Documents = split on
  EOS 50279, `drop_partial_docs` (only documents wholly inside a window), as in E03's default.
- **Scope of an occurrence.** *code* if its file is under `starcoder/` (The Stack; the same definition
  as `code_share`), else *text*. Proof-Pile-2 (incl. AlgebraicStack) and StackExchange count as text.
  *all* = code + text.
- **Recipes.** All 25 with β in `results/beta_fine/step69369-seed-default/`. No exclusions.
  Code share (token share of `starcoder/` files, `src/confounder_analysis.source_shares`) is exactly 0
  for 18 recipes: c4, fineweb-pro, fineweb-edu, falcon ×6, dclm ×7, dolma1_7-no-code,
  dolma1_7-no-math-code. Families: `src/decade_metrics.FAMILY` (dolma 6, falcon 6, dclm 7, mix 3,
  fineweb 2, c4 1).

## 3. What is counted (exact)
- **Decoding.** Token ids → the exact bytes the byte-level decoder emits (special tokens → nothing;
  checked byte-identical to `tokenizer.decode` on 2,275 real documents). Each byte offset maps to its
  token index exactly.
- **Numbers.** ASCII byte regex `(?<![0-9A-Za-z_])[0-9]+(?![0-9A-Za-z_])`, leading zeros stripped,
  value 0…10000. (Differs from α's `\b\d+\b` only for non-ASCII digits/letters next to digits.)
  "3.14" gives 3 and 14, as in α.
- **Pairs.** Every unordered pair of numbers in the same document whose first-byte token indices
  differ by ≤ 20. Stored as a symmetric histogram on fine bins m = floor(24·log10 v) (v ≥ 1; 0 has its
  own bin) and a histogram of |log10 a − log10 b| (step 0.005; pairs with a 0 excluded).
- **Context of each occurrence.** Looking at the 24 bytes before and after, the **first** rule that
  fires wins (regexes in `src/e16_cooccurrence.py` at this commit):
  1. *date*: part of a full date `d<s>m<s>y` (same separator `-`, `/` or `.` twice, middle field ≤ 31, an
     outer field of 2 or 4 digits), or a month name right before/after;
  2. *index*: `name[n]`, `name[n:`, `[..:n]`;
  3. *comparison*: `<, >, <=, >=, ==, !=` before or after (not an HTML tag), or "more/less/greater/fewer/
     larger/smaller than", "at least/most";
  4. *arithmetic*: operand then `+` or `*` before; `operand ␣-␣`, `␣/␣`, `␣%␣` before; same patterns after;
  5. *range/loop*: `range(`, `..`, `...`, `a-b` without spaces, en/em dash, "from a to b", "between a and
     b", "a to b", `for (… =` / `for … in`;
  6. *year*: a 4-digit value 1800–2099 not caught above;
  7. *money/unit*: currency sign/code before, or `%`, `°`, a unit/time/size word after;
  8. *plain*: everything else.
  For metrics, *date* and *year* are merged into **date_year** (7 types, as asked).

## 4. Metrics (per recipe, per scope all / text / code)
| Metric | Definition |
|---|---|
| `closeness` | median of the |Δlog10| histogram over pairs |
| `same_cross` | pairs with both numbers of the same digit length / pairs of different length (numbers ≥ 1) |
| `pmi_beta` | 1/3-decade bins k = 0…12 (centre 10^(k/3), edges ±1/6 decade; bin k ↔ β group k−3). Joint counts C (symmetric), P = (C+0.5)/Σ, PMI = log P − log p_k − log p_l; double-centre; top eigenvector (largest eigenvalue), oriented to rise with k; β fitted with `src/beta_fine.fit_continuous(k/3 − 1, v_k)` on k ∈ {4,5,7,8,10,11} (= groups 1,2,4,5,7,8) |
| `share_<type>` | share of number occurrences in each of comparison, arithmetic, range, index, date_year, money_unit, plain |
| `pmi_beta_noyear` | the same, from pairs in which neither number is a date/year occurrence (rules 1 and 6) |

A metric is NaN if its scope has < 1,000 pairs (or < 1,000 occurrences for shares). So code-scope
metrics exist only for the 7 code recipes.

**Known property of `pmi_beta`** (from planted data, before freezing). If co-occurrence falls off as a
Gaussian in log distance, `pmi_beta` = 1.00. If it falls off exponentially in log distance, the top
eigenvector is sine-shaped and `pmi_beta` ≈ 0.76. If it falls off in *linear* distance, `pmi_beta` ≈ 8–9.
So it ranks recipes from log-like to linear-like co-occurrence but is not on β's absolute scale.
Only correlations are tested.

### 4a. Found in the pilot (before freezing, no β seen): years break `pmi_beta`
On the pilot (4 recipes × 200 windows), the top PMI eigenvector is a clean number line in every bin
except k = 10 (1468–3162, the year bin). Years co-occur with small numbers ("May 3, 1990"), so bin 10
drops to about 0 where the line predicts about +0.35. Bin 10 is one of the six fit points, so the fit is unstable:
`pmi_beta` = 0.33, 0.40, 0.69 and **403** (= the fit bound e^6) for falcon, dclm-baseline, c4, dolma1_7.
Without date/year occurrences the line is smooth in all four, and `pmi_beta_noyear` = 0.69–1.29.
**Owner's decision:** both versions are co-primary (§7). Both stay in the confirmatory family.

**Scale.** `pmi_beta` and `pmi_beta_noyear` enter every test as **log10** of the fitted B, so a fit at its
bound (e^6 = 403) cannot dominate a Pearson r. (Decided before freezing, after the pilot showed the bound hit.)

## 5. Target
β = `fit_continuous(log10 n − 1, PC1)` over the prompts in groups {1,2,4,5,7,8} (the inside-length bands),
using the stored PC1 (PCA fitted on all 10 groups in E06; only 5 PCs were saved, so no refit),
**mean over hidden-state layers 5–11** (index 0 = embeddings), **median over seeds 45, 46, 47**.

## 6. Tests (all 25 models, no exclusions)
For each metric x:
1. `r_all`: Pearson r(x, β), n = 25 (Spearman also reported);
2. `r_within_family`: r after subtracting family means from x and β;
3. `r_partial_code`: r of the residuals of x and β after OLS on code share (with intercept);
4. `r_zero_code`: r among the 18 zero-code recipes (**the key test**);
5. `lofo`: leave one family out, OLS β ~ x on the rest, predict the held-out family; RMSE over 25,
   compared with predicting the training mean (`lofo_ratio` < 1 = better than the mean).
Code-scope metrics (n = 7) get only a descriptive r over the code recipes.

**Chance baseline.** The confirmatory set is the 22 metrics of scopes *all* and *text*. 1,000 times: permute β
across the 25 recipes (tests 1–3) and, independently, within the 18 zero-code recipes (test 4); recompute
tests 1–4 for all 20 metrics; keep the best |r| per test and over all tests. Reported: the observed best
|r|, the null's 95th percentile and a family-wise p = (1 + #null ≥ observed)/1001, per test and overall.
In the zero-code recipes *all* = *text*, so test 4 effectively has 11 distinct metrics.

## 7. Predictions
- **Primary (P1a, P1b; co-primary).** `all:pmi_beta` (P1a) and `all:pmi_beta_noyear` (P1b), as log10,
  correlate **positively** with β among the 18 zero-code recipes. One-sided permutation test (10,000
  permutations within the 18), **each at p < 0.025** (Bonferroni for two primaries). P1 holds if at least
  one passes; we report which.
- **Secondary, directional hunches (tested two-sided, inside the family-wise null):** tighter
  co-occurrence → more log-like → lower β, so `closeness` r > 0 and `same_cross` r < 0. More
  operations on magnitudes → more linear → higher β, so `share_arithmetic`, `share_comparison`,
  `share_range`, `share_index` r > 0, and `share_plain` r < 0. No prediction for `share_date_year`
  or `share_money_unit`.

## 8. Verdict rules
- **SUPPORTED:** P1 holds (P1a or P1b), AND the zero-code test beats chance (family-wise p < 0.05), AND the best
  zero-code metric has `lofo_ratio` < 1.
- **PARTLY:** P1 holds or the zero-code test beats chance, but not all three.
- **NOT SUPPORTED:** neither P1 nor the zero-code family-wise test. If the overall best |r| is also
  below the null's 95th percentile, we report that "how numbers appear" is **no better than shuffled β**.
- Tests 1–3 are reported with their family-wise p but do not change the verdict, because the 7 code
  recipes (all dolma/mix) dominate them.

**Power.** With n = 18 and one-sided α = 0.025, a true r of about 0.47 is found half the time, and
r ≈ 0.62 is needed for 80 % power. A null result therefore rules out only strong effects.

## 9. Compute
Ran on CPU in the Claude Code cloud container (4 cores, data over HTTPS from the Hugging Face Hub), no paid cloud:
26.2B tokens in about 1.5 h. One restart after a Hugging Face rate limit (finished batches were cached; resumed).
