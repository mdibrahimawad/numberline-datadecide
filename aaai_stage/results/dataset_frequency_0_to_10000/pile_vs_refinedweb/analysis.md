# Number-Frequency Analysis, 0--10000

Inputs:

- Pile Uncopyrighted: `results/pile_uncopyrighted/0_to_10000/counts_0_to_10000.csv`
- Falcon RefinedWeb: `results/refinedweb_full_modal/0_to_10000/counts_0_to_10000.csv`

The totals below are the mass inside the analyzed range only, not all integer
matches in the full corpus.

| Dataset | In-range count | Value power alpha | Value R2 | Zipf rank s | Zipf R2 | N50 | N90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pile Uncopyrighted | 9,441,269,121 | 1.50 | 0.88 | 1.59 | 0.98 | 8 | 1157 |
| Falcon RefinedWeb | 12,296,915,130 | 1.42 | 0.79 | 1.59 | 0.98 | 19 | 2009 |

Key readout:

- Both corpora are strongly Zipf-like by rank: rank-frequency fits have
  s about 1.59 and R2 about 0.98.
- Pile is more concentrated at very small integers: 52.52% of its 0--10000
  mass is in 0--9, versus 37.67% for RefinedWeb.
- RefinedWeb has a much stronger calendar-year band: 14.35% of its in-range
  mass is in 1900--2025, versus 6.28% for Pile.
- The cumulative profile reflects that difference: Pile reaches 50% of
  in-range mass by N=8 and 90% by N=1157; RefinedWeb reaches 50% by N=19 and
  90% by N=2009.

Main figures:

- `figs/cmp_01_semilogy_overlay.pdf`: direct frequency overlay.
- `figs/cmp_02_value_loglog_fit.pdf`: value-space power-law fit.
- `figs/cmp_03_zipf_rank_frequency.pdf`: rank-frequency Zipf fit.
- `figs/cmp_04_cumulative_share.pdf`: cumulative mass by integer value.
- `figs/cmp_05_mass_roundness_bars.pdf`: small-number, round-number, and year-band mass.
- `figs/cmp_06_year_band.pdf`: focused 1800--2025 calendar-year band.
