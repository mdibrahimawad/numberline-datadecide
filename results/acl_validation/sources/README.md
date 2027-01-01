# H1 | StarCoder versus StackExchange

[Original HPC archive](source-results.tar.gz) · [Protocol](../../../experiments/acl_validation/SOURCE.md) · [Plan](trial/plan.json) · [All 20 runs](arms.csv) · [Paired contrasts](contrasts.csv) · [Full effects](trial/effects.json)

All five data seeds completed four 300M continuations each, with 16,777,216 tokens per run. Arm codes are 00 C4, 10 StarCoder, 01 StackExchange and 11 both. Each source replaces 12.5% of C4. The primary contrast is unfiltered_beta / swap (10 minus 01). Mean Δβ was +0.02585 with a paired 95% t interval of [−0.01190, +0.06360]. The direct comparison is inconclusive. Retain seed 9302, which had low initial copying and the largest contrast.

The original archive contains the executed scripts, environment, sampled data manifest, traces and layer summaries. All 20 input token hashes matched the staged samples. Recomputing the metrics from the saved layer fits and the contrasts from the five block summaries reproduced the reported results. Raw hidden states and weights remain on HPC. The archive SHA-256 is ee557c5e8e376a2a11fc3cdf76b059ba12febfb99e14ae9ec47e0382e61331ed.
