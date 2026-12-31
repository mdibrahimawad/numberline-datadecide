# Does StarCoder shift β differently from StackExchange?

## Run on the HPC

Use one permitted GPU, preferably Lab 4 RTX 5000 Ada. Use persistent work storage with at least 55 GiB free (check your own quota), internet access to PyPI and Hugging Face, Python 3.10–3.12 with venv, and a driver compatible with PyTorch 2.6 CUDA 12.4. The job installs its own environment and downloads the pinned model and verified data. No login-node computation. Follow lab reservations and account limits. The lab guide does not establish the GPU request flag, allowed wall time or batch policy. Confirm your allocation type before submitting.

If the lab permits Slurm batch jobs and automatically assigns the workstation GPU, unpack the bundle in work storage and submit from the extracted directory.

```bash
tar -xzf acl-sources.tar.gz
cd acl-sources
sbatch hpc/run_sources.sh
```

If the site manages GPUs as Slurm GRES, use `sbatch --gres=gpu:1 hpc/run_sources.sh` instead. For an interactive allocation, run `bash hpc/run_sources.sh` from the package root **on the allocated compute node** with SLURM_SUBMIT_DIR set to that directory. Keep the allocation active. The launcher refuses known login nodes. Ensure local rules allow the entire slot.

Monitor `source-<jobid>.log` for batch jobs. The limit covers setup, pilot, training, evaluation and packaging within the job. Slurm queue time is outside this limit. The outer timeout is 14 h 55 min with a 30 s kill grace, shortened when Slurm advertises an earlier end. A deadline or failure can leave incomplete results. Never combine incomplete runs as a full study.

Success produces **source-results.tar.gz** with summaries and sample manifest. Preserve **weights/** and **trial/** separately on durable storage. These contain 20 final checkpoints, raw prompt and copy records, and hidden states. They are deliberately excluded from the small summary archive. Save the job log as well. A second launch in the same directory will refuse existing training outputs.

## Fixed design

Start each arm from the same pinned 300M no-code checkpoint. Each seed has four arms, run in a deterministic shuffled order. See SOURCE_DATA.md for sampling. The digits denote StarCoder and StackExchange inclusion, respectively.

| Arm | C4 | StarCoder | StackExchange |
|---|---:|---:|---:|
| 00 | 100% | 0 | 0 |
| 10 | 87.5% | 12.5% | 0 |
| 01 | 87.5% | 0 | 12.5% |
| 11 | 75% | 12.5% | 12.5% |

Benchmark a discarded 64-microbatch training run and an evaluation from the untouched parent. Choose the largest common dose of 8192, 4096 or 2048 microbatches predicted to fit all 20 runs with 30% slack plus five minutes. Stop before the study if even the minimum cannot fit. Timing alone determines dose. The pilot changes no study weights. Each microbatch has eight sequences of 256 tokens. Each arm gets 16.78M, 8.39M or 4.19M input tokens including C4. These short continuations can miss effects of longer training. Use FP32 weights, BF16 autocast for training where native, otherwise FP32. AdamW updates every four microbatches on next-token cross-entropy, peak learning rate 0.00003, 5% warmup, cosine decay to 10%, betas 0.9/0.95, decay 0.1, gradient norm cap 1. No selection among checkpoints.

## Analysis fixed before outcomes

Primary outcome is **β(10) − β(01)** on identical initial joined copy prompts without conditioning on copy success. This compares equal doses against exactly the same C4 background. β uses the same continuous six-band fit after ten-band PC1, averaged over layers 5–11 then median across prompt seeds 45–47. Each seed supplies 100 initial prompts per band. Use the correct-copy filtered estimate as the paper-protocol check and the intersection of initial successes as a selection sensitivity check. Report P3, copy rates by band, fit quality, boundary hits and failures. Missing support stays missing. Inspect unstable axes, boundary fits and discrepancies before interpreting.

Use all five paired **data seeds**. Report individual differences, their mean, approximate paired t interval and leave-one-out means. The five repetitions share one parent. Intervals describe continuation variability conditional on that parent and assumptions about seed differences. With five pairs a two-sided exact sign test cannot reach 5%. Secondary intervals are descriptive with no multiple-testing correction.

- A positive swap interval excluding zero supports a larger β under StarCoder at this dose. A negative interval excluding zero favors StackExchange. An interval crossing zero is inconclusive.
- To say StarCoder increased β relative to C4 also require a positive 10−00 estimate with interval above zero. Inspect 11−01 for dependence on StackExchange. Report the corresponding StackExchange effects, averaged factorial effects, 11−00 and interaction 11−10−01+00. A positive swap alone could reflect a decrease from StackExchange. A nonsignificant estimate cannot establish absence.
- A sign reversal across copy filters, unstable fits or large dependence on one seed limits interpretation. No inference about all code, the original pretraining trajectory, or semantic mediation follows from this experiment.

To reproduce summaries, use `src.acl_validation.source_eval.summarize` on each seed's dictionary mapping the four arm strings to their NPZ paths, then `src.acl_validation.source_trial.report` on the five summaries in seed order. Keep the parent baseline NPZ as a diagnostic. The matched C4 arm controls for continued training.
