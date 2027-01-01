# ACL 2027 | Final RunPod evaluation

The [original export](run-export.tar.gz) matched the recorded SHA-256 bafee88f00ecdd4ad2b6ea8c4aaf649579ce4a4c8ba9ad038461931935d677df. All 12 pilot and 12 full cells passed the packaged integrity checker against the original worker. Full cells took 278.23 seconds in total, excluding setup and checkpoint loading. Full and pilot identities differ. No repeat is indicated for these protocols.

| Checkpoint | E3 change in high vs low log odds, low / high target | E4 mean improvement in distance to clean, comma / semicolon | E6 eligible strata |
|---|---|---|---|
| 300M no code | −.0118 / +.0282 | +.740 / +.471 | 0/4 |
| 300M code | −.0213 / +.0369 | +.327 / +.383 | 0/4 |
| 1B no code | −.0037 / +.0085 | +1.685 / +1.360 | 0/4 |
| 1B code | −.0472 / +.0363 | −1.295 / −.447 | 0/4 |

**E3, 158.52 s.** Each checkpoint used 768 decoder training rows, 112 validation rows, 56 matched pairs in both roles and three geometry panels of 1,000 prompts under five conditions. These are 15,000 geometry prompt evaluations per checkpoint, not independent observations. All passed geometry movement and stability. Increasing the dose favored the lower answer for low targets and the higher answer for high targets on average. The expected shift toward the higher answer in both roles failed everywhere. The 1B code checkpoint also failed monotonicity. Report the failed behavioral prediction alongside the geometric change. Do not infer that geometry is irrelevant to behavior.

**E4, 111.63 s.** All passed baseline controls with 120 suffixes per checkpoint, resampled in 101 clusters. Three passed the residual restoration rule. On 1B code, restoration increased absolute distance to clean on average in both directions, despite positive signed attenuation. Overshoots occurred on 61.7% and 55.0% of items. The required four-checkpoint replication failed. Component tests were correctly skipped there. For the other three, attention restoration reproduced residual restoration as expected structurally. The exploratory MLP rule passed on both no-code checkpoints and failed on 300M code. Do not claim a unique circuit or a causal code-training difference. Report the exception with the three successes.

**E6, 8.08 s.** Per checkpoint, 192 pairs × two widths × two operations × two presentation orders gave 1,536 plain prompts. None of 16 strata reached 70% in both orders. All 6,144 plain decisions were recorded. No joined/spaced trials qualified. The spacing effect is unestimated. The printed adjusted p=1 values are placeholders, not observed null results. Keep this coverage failure visible wherever transfer is discussed. A different comparison assay would be a new study.

## Audit scope

Recreated designs with the packaged tokenizer. Rechecked saved geometry summaries, role signs, no-op and reversal scores, paired and clustered bootstrap reports, restoration distances, ordering scores, gates and skip decisions. The replay reuses the worker's statistics routines and separately calculates key decision quantities. It cannot reproduce GPU forward passes, refit the decoder from hidden states or independently certify model execution from an export alone. No evidence of premature termination or a code fault requiring a repeat emerged.

## Reproduce from the repository root

The worker and protocols were introduced at `f40ff31`. See [geometry](../../../next/warp.md), [mechanism](../../../next/mechanism.md) and [ordering](../../../next/ordering.md). The numbers refer to research problems 3, 4 and 6. Older E-series studies use different numbering.

Use Python 3.12 with the [worker dependencies](../../../next/requirements.txt) and PyTorch 2.6.0. Run the following on CPU.

```bash
bash results/acl_validation/next/replay.sh
```

This checks [the archive digest](SHA256SUMS), rebuilds the worker package, extracts the export into a temporary directory and runs [the replay](verify.py). It compares all three reports with [pilot timings](pilot.txt), [full decisions](full.txt) and [recomputed diagnostics](replay.txt). The script prints the temporary directory for inspection. It requires no model downloads. Exact text comparisons may be sensitive to library versions.

Inside the archive, each `output/full/<checkpoint>/` contains `warp/warp.json`, `mechanism/mechanism.json`, `ordering/plain.json` and `ordering/comparison.json`. Each study has a `done.json` with hashes and environment metadata. Keep `output/pilot/` separate from the evidence. The log is in `output/worker.log`.
