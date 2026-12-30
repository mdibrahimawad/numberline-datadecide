# Rebuttal GPU runs: operations log (times UTC, 2026-10-28)

Budget: $200 cap (hard worst case $300). Pods were created by hand in the RunPod console; there is
no RunPod API key on the laptop, so pods are terminated by hand in the console.

## Pods

| shard | pod id | GPU | disk | SSH | started | deadline |
|---|---|---|---|---|---|---|
| new | ljqirg80b1kwep | 1x H100 SXM | 400 GB | root@103.207.149.57 -p 12340 | 13:48 | 23:47 |
| paper | mi17ssi9yogi1e | 1x H100 SXM | 500 GB | root@213.181.105.225 -p 16774 | 13:52 | 01:52 (Oct 29) |
| dd_ckpt | 1zp8qw1cw9ke2u | 1x A100 SXM 80GB | 200 GB | root@185.216.23.188 -p 21849 | 13:52 | 23:52 |
| dd_seeds | sw8epqhq4ch5z8 | 1x A100 SXM 80GB | 200 GB | root@154.54.102.46 -p 16830 | 13:53 | 23:53 |
| k2 | 9iljxkm25zqgw9 | 2x H100 SXM | 300 GB | proxy only: 9iljxkm25zqgw9-6441213e@ssh.runpod.io (no TCP 22) | 13:54 | 17:54 |

Image: runpod/pytorch 2.13 template (Ubuntu 24.04, Python 3.12, CUDA 12.8). Setup:
`rebuttal/setup_pod.sh`; shards: `rebuttal/jobs.py`.

## Where the logs are

On each pod, `/workspace/out/` (pulled to `results_rebuttal/<shard>/` every 10 min by
`rebuttal/pull_loop.sh`; log of pulls in `results_rebuttal/pull.log`):
- `setup.log`: environment setup
- `runner_<shard>.log`: one line per job (time, exit code, seconds)
- `jobs_<shard>.log`: full stdout/stderr of every job
- `prefetch_<shard>.log`: background downloads of the next job's model
- `gpu_util.csv`: timestamp, GPU index, utilisation %, memory MiB, power W, every 10 s
- `ops.log`: interventions made on that pod
- `FAILED`, `DONE`, `PROGRESS_<shard>`

Laptop: `results_rebuttal/watch_events.log` (every watcher event: setup, errors, progress, DONE,
idle GPU, disk > 85%, unreachable).

## Timeline

- 13:46 rb-new reachable; smoke test OK (H100, 400 GB, Ubuntu 24.04).
- 13:46 The pod's own RUNPOD_API_KEY is refused by rest.runpod.io (HTTP 403), so the on-pod
  self-delete watchdog was not armed. Deadlines are recorded in /workspace/DEADLINE_EPOCH only;
  pods must be terminated by hand.
- 13:48-13:54 Setup + shard started on all five pods (k2 via the SSH proxy: code and HF token sent
  base64 through the terminal with echo off; md5 verified).
- 14:03 Found: pip resolved transformers 5.21 next to vllm 0.11.0; vLLM's tokenizer wrapper fails
  (`GPT2Tokenizer has no attribute all_special_tokens_extended`) and every vLLM job fell back to HF
  generation. Results of those jobs are valid (same greedy filter, slower).
- 14:05 Fix: `transformers>=4.56,<5` (4.57.6) in venv-vllm on new, paper, k2; vLLM tokenizer test
  OK. setup_pod.sh pinned for future pods.
- 14:05 paper jobs 6, 7 (open_llama 7b/13b) failed (exit 1) because they started during the
  reinstall; rerun by restarting the runner (finished jobs are skipped: result.json exists).
- 14:07 Runners restarted on new, paper, k2.
- 14:10 k2: LLM360/K2 download (Xet backend) stalled at 18/27 shards, 0 MB/s. Restarted with
  hf_transfer (HF_HUB_DISABLE_XET=1): ~300 MB/s; stalled again on the last shard; restarted with a
  20 min timeout; 27/27 at 14:25.
- 14:21 GPU-idle analysis: per small-model job ~120 s = load/download 26 s + torch.compile 15 s +
  vLLM engine init 24 s + generation ~10 s + HF extraction ~17 s. Changes: vLLM `enforce_eager=True`
  (rebuttal/engine.py) and background prefetch of the next job's model (rebuttal/jobs.py).
  Runners restarted on new and paper (current job lost, ~2 min each). DataDecide shards use the
  colleague's runner (8 models in parallel, own prefetch) and were left running (GPU 100%).
- 14:22 GPU utilisation logging (gpu_util.csv) started on all pods; laptop pull loop started.
- 14:27 hf_transfer prefetch stalled near the end of a file on rb-new (same as K2) and pre-allocates
  full size (resume from such a partial would corrupt weights). Killed it and removed all
  `*.incomplete` blobs. Prefetch now uses the default downloader, gets 30 s grace after the job
  ends, then is killed and its partial files removed; it starts only once a job has run 10 s (so
  skipped, finished jobs do not trigger downloads).
- 14:29 new and paper runners restarted in the gap between jobs (no job lost). Jobs on new now take
  ~52 s each instead of ~120 s.
- 14:30 DataDecide pace: dd_ckpt early checkpoints (step2500) need many filter retries (up to 31 min
  per model); ~80 min per checkpoint, est. 4-5 h total. dd_seeds ~10-35 min per seed revision.
- 14:31 k2 job 1 (K2 fine probe, vLLM TP=2 filter + HF extraction) done in 171 s: 1000/1000
  prompts accepted per seed, layer 14, beta_fine .82 (seed CI .70-.95) but fit R^2 only .17.
- 14:32 Work stealing armed on rb-k2 (/workspace/k2steal.sh): when the k2 shard writes DONE, delete
  the K2 cache (130 GB) and run paper's vLLM comparison jobs on both GPUs: GPU0 `--jobs 50-39`,
  GPU1 `--jobs 37,35-31,28-24` (tags k2gpu0/k2gpu1). `rebuttal/pull_k2.sh` pulls rb-k2's
  /workspace/out every 5 min through the proxy (tar | base64) into results_rebuttal/k2/ and copies
  new comparison/*.json to rb-paper, whose runner then skips those jobs.
- 14:36 GPU loggers started inside tmux had died when runner sessions were restarted (new, paper at
  14:29; k2 at 14:24); restarted as detached nohup processes. gpu_util.csv has a gap 14:24/14:29-14:36
  on those pods. Watcher idle alert now uses the 5-min mean of gpu_util.csv (instantaneous samples
  of short 1B-model jobs read 0% most of the time even when jobs run back to back, ~38 s each).
- 14:36 paper job 13 (starcoderbase 15B, .bin weights only) slow to load (~7.5 s per shard x 7 after
  re-download); k2 comparison job: both H100 at 100%, ~690 W.
- 14:47 new jobs 17-19 (starcoderbase 1b/3b/7b, letter-control conditions) FAILED: `num_tokmatch`
  cannot be built for StarCoder's digit-by-digit tokenizer (no token length shared by all four
  magnitude groups: numeral token length is fully confounded with magnitude). The vLLM "engine core
  died" message was a consequence of that ValueError. probe.py now skips a condition that cannot be
  built, records it in `skipped_conditions`, and runs the rest (num_ind, let_ind, let_fixedlen).
- 14:52 new runner restarted (job 20 starcoderbase-15B would have failed the same way); 17 now passes
  the filter. Note: a first restart attempt passed the pkill pattern on the ssh command line and
  killed its own ssh session (exit 255); redone via a stdin script.
  For the rebuttal (a1nj Q4): for digit-level tokenizers token-matched numerals do not exist, which
  is why the equal-length letter control (let_fixedlen) is the informative control there.
- 15:15 rb-new helper armed (/workspace/newhelp.sh): after the new shard's DONE, run paper's OLMo-env
  comparison jobs 38,36,30,29 (BTLM, Crystal, OLMo-7B-Twin, OLMo-7B; rb-k2 has no OLMo env).
  `rebuttal/sync_to_paper.sh` copies rb-new's comparison/*.json to rb-paper every 5 min.
- 15:15 First analyses (results_rebuttal/FINDINGS.md): equal-length letters remove the letter
  ordering in StarCoderBase (|rho| .06-.11); FineWeb out-of-sample alpha-beta test is null (n = 6).
- 15:11-15:24 All 1-GPU vLLM comparison jobs FAILED (paper 24-28, k2 helper 50-43): vllm 0.11
  EngineCore crash in prompt_logprobs ("The size of tensor a (278) must match the size of tensor b
  (349) at non-singleton dimension 0"). Disabling prefix caching did not help. K2 (TP=2) had scored
  fine with vLLM. Comparison jobs (all but K2) switched to the HF backend (`--backend hf`, batch 16
  for >= 13B), which is the backend verified against the appendix.
- 15:26 Re-partitioned the remaining comparison jobs: rb-k2 GPU0 50-43 (FineWeb), GPU1 42-39,37
  (LLM-JP, OLMo-3-32B); rb-paper forward from 29 (restarted between jobs); rb-new after its OLMo jobs
  (38,36,30,29) runs 35-31. new shard finished 15:18 (FAILED file holds only the jobs 17-19 failures
  from before the probe fix; all 24 have results).
- Note: the FAILED_JOBS watcher alert also fires on an empty FAILED file (a single newline).
- 15:48 rb-new: newhelp (38,36 done; 30 duplicate killed, 29 skipped after copying rb-paper's
  results to rb-new) -> newhelp2 (paper 35-31) running -> newhelp3 armed (dd_seeds comparison jobs
  27-20). `rebuttal/sync_results.sh` (generic TARGET) copies rb-new's comparison results to
  rb-dd_seeds every 5 min. HF comparison timings: 1-2B ~3-6 min, 7B ~8-18 min (Crystal 18 min).
- 15:50 Analyses added (rebuttal/gpu_analyses.py): R5 paper models 10-group beta, R1/R2 DataDecide
  checkpoints/seeds incl. fixed-layer beta, R6 comparison vs beta. See FINDINGS.md.
- 16:27 HF comparison is slow for >= 13B (llm-jp-3-13b 59 min, open_llama_13b ~45 min). rb-paper was
  duplicating job 28 (open_llama_13b, running on rb-k2 GPU0 since 15:54): killed, runner restarted
  with `--jobs 1-27,29-36,38-50`. Job 37 (OLMo-3-32B, ~2 h on one GPU with HF) moved to rb-k2
  (/workspace/k2final.sh): after GPU1 finishes 41-39 and GPU0 finishes 28, run it with vLLM TP=2
  (worked for K2), falling back to HF over both GPUs.
- 15:58 dd_ckpt shard DONE (6/6 checkpoints, no failures); rb-dd_ckpt now runs dd_seeds comparison
  jobs 27-21 (cheaper A100); rb-new's dd_seeds helper cancelled so rb-new can be terminated after
  its paper jobs (35-31).
- 16:45 dd_seeds shard DONE (2 seed revisions + 25 comparisons, no failures). All results of rb-dd_ckpt and rb-dd_seeds pulled (results_rebuttal/dd_ckpt 72M, dd_seeds 25M). Both A100 pods can be terminated.
- 16:37 rb-new: all its work done (own shard + paper 38,36,35-32); results pulled and synced to rb-paper; rb-new can be terminated.
- 16:41 paper shard DONE (21 fine-protocol + comparisons; job 40 deliberately killed as a duplicate of rb-k2 GPU1). Results pulled; rb-paper can be terminated. Remaining comparisons come from rb-k2 (open_llama_13b, llm-jp-3-3.7b, OLMo-3-32B).
- 17:28 OLMo-3-32B comparison done (0/1-shot, HF over both GPUs; accuracy 1.000). All experiments complete; final rb-k2 results pulled (results_rebuttal/k2). rb-k2 can be terminated. Rebuttal pushed to Overleaf (each response <= 1500 characters).
