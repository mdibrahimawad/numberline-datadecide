# CultureX Integer-Frequency Summary

Source CSV: `smth.csv`

The file already contained integer counts for `0 <= N <= 10000`, so no Modal
count pass was needed. The copied normalized artifact is:
`results/culturex/0_to_10000/counts_0_to_10000.csv`.

| Dataset | In-range mass | alpha_N | R2_N | rank Zipf s | rank R2 | N50 | N90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CultureX | 116.522B | 1.48 | 0.79 | 1.65 | 0.98 | 19 | 2014 |

Magnitude-bin mass:

| Bin | Raw mass | Mean count per integer |
|---|---:|---:|
| [0, 10) | 41.987B | 4198.71M |
| [10, 100) | 40.996B | 455.51M |
| [100, 1000) | 11.246B | 12.50M |
| [1000, 10000] | 22.293B | 2.48M |

Interpretation: CultureX has a high value-space exponent, close to Pile and
higher than RedPajama/RefinedWeb. It also has a large year-band mass: 15.90% of
the in-range integer mass lies in 1900--2025, with N90 at 2014.
