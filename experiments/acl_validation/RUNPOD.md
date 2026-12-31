# RunPod GPU diagnostic

For speed use one dedicated on-demand pod with two RTX 4090s (24 GB each), 64 GB system RAM and 8 or more vCPUs, a recent Linux PyTorch CUDA 12.4+ image with Python 3.10–3.12 and venv, JupyterLab and at least 50 GB free in /workspace. A single A10 or L4 also works in principle. The launcher automatically runs 300M on device 0 and 1B on device 1 when two GPUs are visible. One GPU runs both sizes sequentially and needs only 32 GB system RAM. Use a total quoted pod rate at or below $4/hour ($2/hour for a single GPU). The $30 allowance must be available to this job under your team account. No Modal credentials are needed.

Upload acl-runpod-fast.tar.gz to /workspace using JupyterLab. In a fresh terminal run

~~~bash
cd /workspace && tar --no-same-owner -xzf acl-runpod-fast.tar.gz && cd acl-runpod && bash runpod_jobs/acl_run.sh pilot
~~~

Keep the terminal open. The script creates an isolated environment, loads four pinned public checkpoints in pairs and discards the pilot representations. Send the timing lines for review. If either pilot fails, save the error and stop before retrying. A .started file prevents an accidental repeat. Never overwrite an existing run directory. The code does not manage the pod lifecycle.

After successful pilot review, on the same pod run

~~~bash
cd /workspace/acl-runpod && bash runpod_jobs/acl_run.sh full
~~~

Download /workspace/acl-runpod/acl-results.tar.gz from JupyterLab, verify the download, and stop the dedicated pod promptly. Return the results archive for analysis. Do not include keys, tokens or your home folder.

Allow 30 minutes for dependency installation and 10 minutes per size for pilots. Full workers time out after 30 minutes per size. Budget three hours including overhead, or $12 at $4/hour. With two GPUs the two pilots overlap, as do the two full jobs. Setup, downloads and the slower worker limit the speedup. This is a planning estimate. The pilot extrapolates forward passes plus loading and excludes CPU probe fitting. It rejects projections above 20 minutes per size. The job does not cap provider charges. The pod keeps billing while idle, after failures and after script timeouts. Set a three-hour reminder when renting and check storage charges even when stopped.

For a source checkout, regenerate frozen inputs with the shared local_freeze function in src.acl_validation.acquire using tokenizers 0.21.4. Compare the inputs_sha256 and source hashes with experiments/acl_validation/parsing_manifest.json before starting. The small distribution already contains these inputs.
