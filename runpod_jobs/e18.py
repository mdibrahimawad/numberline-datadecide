"""E18 Stage A on ONE GPU pod: A1, A2 and A3/A4 run side by side on the card; every finished
file is uploaded to a private Hugging Face dataset; the pod deletes itself when all is done.

    python -m runpod_jobs.e18 --upload-hf numberline-e18-results --delete-pod-when-done --max-hours 4

Finished models (already in results/e18/ of the checkout, or uploaded earlier) are skipped.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from runpod_jobs.beta import _hf
from runpod_jobs.pod import terminate_this_pod

ROOT = Path("results/e18")
JOBS = (
    ["-m", "src.e18_stage_a", "run", "--part", "a1", "--device", "cuda"],
    ["-m", "src.e18_stage_a", "run", "--part", "a2", "--device", "cuda"],
    ["-m", "src.e18_context_behaviour", "run", "--models", "a34", "--device", "cuda"],
)
AFTER = (["-m", "src.e18_context_behaviour", "run", "--models", "all25", "--device", "cuda"],)


def _restore(api, repo: str) -> None:
    """Pull files uploaded by an earlier pod, so a rerun resumes."""
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo, repo_type="dataset", local_dir=".", allow_patterns=["results/e18/*"],
                          token=os.environ.get("HF_TOKEN"))
    except Exception as exc:  # noqa: BLE001
        print(f"[e18-pod] nothing restored ({exc})", flush=True)


def _sync(api, repo: str, done: set[str]) -> int:
    from huggingface_hub import CommitOperationAdd

    files = [p for p in ROOT.rglob("*") if p.is_file() and ".tmp." not in p.name and str(p) not in done]
    if not files:
        return 0
    ops = [CommitOperationAdd(path_in_repo=str(p), path_or_fileobj=str(p)) for p in files]
    for attempt in range(6):
        try:
            api.create_commit(repo, ops, repo_type="dataset", commit_message=f"e18: {len(files)} files")
            done.update(str(p) for p in files)
            return len(files)
        except Exception as exc:  # noqa: BLE001
            print(f"[e18-pod] upload attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(min(120, 10 * 2 ** attempt))
    return -1


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--upload-hf", required=True)
    p.add_argument("--delete-pod-when-done", action="store_true")
    p.add_argument("--max-hours", type=float, default=4.0)
    a = p.parse_args(argv)
    api, repo = _hf(a.upload_hf)
    print(f"[e18-pod] results -> https://huggingface.co/datasets/{repo}", flush=True)
    _restore(api, repo)

    if a.delete_pod_when_done:
        def deadline():
            time.sleep(a.max_hours * 3600)
            _sync(api, repo, uploaded)
            terminate_this_pod(f"--max-hours {a.max_hours} reached")
        threading.Thread(target=deadline, daemon=True).start()

    uploaded: set[str] = set()
    env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore"}
    procs = [subprocess.Popen([sys.executable, *j], env=env) for j in JOBS]
    while any(pr.poll() is None for pr in procs):
        time.sleep(120)
        n = _sync(api, repo, uploaded)
        if n:
            print(f"[e18-pod] uploaded {n} files", flush=True)
    codes = [pr.returncode for pr in procs]
    for j in AFTER:
        codes.append(subprocess.call([sys.executable, *j], env=env))
    ok = _sync(api, repo, uploaded) >= 0 and all(c == 0 for c in codes)
    print(f"[e18-pod] exit codes {codes}; all uploaded: {ok}", flush=True)
    if a.delete_pod_when_done and ok:
        terminate_this_pod("E18 Stage A done and uploaded")
    elif a.delete_pod_when_done:
        print("[e18-pod] something failed: pod kept until --max-hours so the log can be read", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
