# P3, P4 and P6 • single RTX 4090

Use the standalone archive from next/package.py. No SSH, scheduler, training-data access or experiment upload is involved. The worker only downloads the four pinned public DataDecide snapshots. One load per checkpoint per phase. The historical H1 study is completely separate.

## Before renting

Verify the current balance, all-in hourly cost including storage, and time available. The historical $25 is an upper planning bound. The cap uses the lesser of remaining credit and $25, reserves $3, and caps the whole worker including install/download. Set AVAILABLE_USD to the **remaining project allowance** or spendable credit, whichever is smaller. Deduct prior charges on every restart. Cap each invocation yourself with MAX_SECONDS. No automated billing access. Worker termination does not stop the rented pod. Stop the instance manually after exporting.

Use one RTX 4090, a CUDA 12.4-compatible driver, Linux x86-64, Python 3.12 with venv, GNU timeout, flock, tar, sha256sum, internet and at least 45 GB free disk for Python, wheels, caches and weights. Keep output and cache on persistent storage. Check clock and nvidia-smi. Install no system-wide packages. The launcher creates .runenv. Keep the same environment between phases. Hash mismatch, missing weights, architecture mismatch, nonfinite data or failed no-op checks stop the worker.

## Pilot first

Upload ACL-next.tar.gz and its digest file into an empty persistent directory. From that directory run the following. Supply actual values at each prompt.

```bash
sha256sum -c ACL-next.tar.gz.sha256
tar -xzf ACL-next.tar.gz
cd ACL-next
read -rp "Remaining allowance in USD: " AVAILABLE_USD
read -rp "Current hourly USD: " HOURLY_USD
read -rp "Worker time cap in seconds: " MAX_SECONDS
export AVAILABLE_USD HOURLY_USD MAX_SECONDS
bash next/start.sh pilot
python3 next/check_output.py output pilot
```

Confirm 12 completed study/checkpoint cells, finite diagnostics, intact checksums, GPU memory and elapsed time. The pilot exercises even gated paths on engineering samples. **Never use pilot effect signs to choose tests.** Review timing and current balance before evaluation. The full geometry path alone may use 15,000 geometry prompts vs 200 in its pilot, with larger CPU eigendecompositions. The mechanism panel grows tenfold and ordering grows 48-fold. These are workload ratios, not runtime guarantees. Defer if the remaining budget cannot cover a conservative estimate.

## Evaluation and export

From ACL-next, re-enter the updated three values above, export them again, then run

```bash
bash next/start.sh full
python3 next/check_output.py output full
sha256sum run-export.tar.gz
```

The full phase requires the intact four-checkpoint pilot on the same package and environment. Competence gates can legitimately skip trials. Export the full run-export.tar.gz plus its digest, including on failure. Save each export before restarting. The worker writes a new export on exit. In case of abrupt instance loss, copy the entire output directory. Resume the same phase from the same directory with updated remaining credit and cap. Only fully hashed study/checkpoint cells resume. A partial cell restarts. Do not delete an adverse outcome or combine results across different code hashes. Wait for the worker to exit before copying files. Keep a private copy of logs and inspect for local paths or credentials before sharing.

Read warp.md, mechanism.md and ordering.md for designs, controls, failed gates and units. The checker verifies file integrity and reports timing. It does not validate a scientific conclusion. Review full score arrays and negative controls before inference. Across-study inference is exploratory. Multiplicity rules are local to each designated problem.
