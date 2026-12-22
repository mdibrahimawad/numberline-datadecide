"""Long-running job agent for ONE RunPod pod: runs the jobs listed in runpod_jobs/queue.json on the
git branch it was cloned from, uploads results + logs to a private Hugging Face dataset, and deletes
the pod after --idle-hours with nothing to do (or at --max-hours, or when the queue says "shutdown").

    python -m runpod_jobs.agent --upload-hf numberline-pod-results --idle-hours 1 --max-hours 72

queue.json: {"shutdown": false, "max_parallel": 3,
             "jobs": [{"id": "e18a", "cmd": "python -m ...", "outputs": ["results/e18"]}, ...]}
A job runs once (its id is remembered in the dataset's pod/status*.json). Each job's stdout/stderr goes
to pod/logs/<id>.log in the dataset. Every 2 minutes: git pull, start new jobs, upload new files.

Several pods at once: start each extra pod with --pod NAME. It reads runpod_jobs/queue_NAME.json and
writes pod/status_NAME.json, and it skips any job that any pod has already finished.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from runpod_jobs.beta import _hf
from runpod_jobs.pod import terminate_this_pod

QUEUE = Path("runpod_jobs/queue.json")
LOGS = Path("/workspace/pod_logs")


def _git_pull(branch: str) -> None:
    subprocess.call(["git", "fetch", "-q", "origin", branch])
    subprocess.call(["git", "reset", "-q", "--hard", f"origin/{branch}"])


def _upload(api, repo: str, files: list[tuple[str, Path]], msg: str) -> bool:
    from huggingface_hub import CommitOperationAdd

    if not files:
        return True
    ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for dst, src in files]
    for attempt in range(5):
        try:
            api.create_commit(repo, ops, repo_type="dataset", commit_message=msg)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[agent] upload attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(min(120, 10 * 2 ** attempt))
    return False


def _finished_elsewhere(api, repo: str, own: str) -> dict[str, dict]:
    """{status file: finished jobs} for every pod status file in the dataset except this pod's own."""
    from huggingface_hub import hf_hub_download

    out = {}
    try:
        names = [f for f in api.list_repo_files(repo, repo_type="dataset")
                 if f.startswith("pod/status") and f.endswith(".json") and f != own]
    except Exception:  # noqa: BLE001
        return out
    for name in names:
        try:
            out[name] = json.loads(Path(hf_hub_download(repo, name, repo_type="dataset", force_download=True)
                                        ).read_text()).get("finished", {})
        except Exception:  # noqa: BLE001
            pass
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--upload-hf", required=True)
    p.add_argument("--branch", default=subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                                              text=True).strip())
    p.add_argument("--idle-hours", type=float, default=1.0)
    p.add_argument("--max-hours", type=float, default=72.0)
    p.add_argument("--pod", default="", help="name of this pod when several run at once")
    a = p.parse_args(argv)
    queue = Path(f"runpod_jobs/queue_{a.pod}.json") if a.pod else QUEUE
    status_name = f"pod/status_{a.pod}.json" if a.pod else "pod/status.json"
    api, repo = _hf(a.upload_hf)
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"[agent] results -> https://huggingface.co/datasets/{repo}; branch {a.branch}", flush=True)

    start = last_busy = time.time()
    running: dict[str, subprocess.Popen] = {}
    finished: dict[str, int] = {}
    sent: dict[str, float] = {}  # path -> mtime uploaded
    env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", "PYTHONWARNINGS": "ignore",
           "HF_HOME": os.environ.get("HF_HOME", "/workspace/hf_cache")}
    try:  # remember jobs this pod's name finished before (an earlier pod with the same name)
        from huggingface_hub import hf_hub_download
        finished = json.loads(Path(hf_hub_download(repo, status_name, repo_type="dataset")).read_text()
                              ).get("finished", {})
    except Exception:  # noqa: BLE001
        pass

    while True:
        _git_pull(a.branch)
        q = json.loads(queue.read_text()) if queue.exists() else {"jobs": []}
        done_elsewhere = {j for d in _finished_elsewhere(api, repo, status_name).values() for j in d}
        for jid, pr in list(running.items()):
            if pr.poll() is not None:
                finished[jid] = pr.returncode
                del running[jid]
                print(f"[agent] job {jid} finished with code {pr.returncode}", flush=True)
        for job in q.get("jobs", []):
            if (job["id"] in finished or job["id"] in running or job["id"] in done_elsewhere
                    or len(running) >= q.get("max_parallel", 3)):
                continue
            log = open(LOGS / f"{job['id']}.log", "a")
            print(f"[agent] starting job {job['id']}: {job['cmd']}", flush=True)
            running[job["id"]] = subprocess.Popen(job["cmd"], shell=True, stdout=log, stderr=subprocess.STDOUT,
                                                  env=env)
        if running:
            last_busy = time.time()

        files = []
        outputs = {o for job in q.get("jobs", []) for o in job.get("outputs", [])}
        for root in outputs:
            for f in Path(root).rglob("*"):
                if f.is_file() and ".tmp." not in f.name and sent.get(str(f)) != f.stat().st_mtime:
                    files.append((str(f), f))
        files += [(f"pod/logs/{f.name}", f) for f in LOGS.glob("*.log")]
        status = Path(f"/workspace/pod_status{'_' + a.pod if a.pod else ''}.json")
        status.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                                      "running": sorted(running), "finished": finished,
                                      "uptime_h": round((time.time() - start) / 3600, 2)}, indent=1))
        files.append((status_name, status))
        if _upload(api, repo, files, f"agent: {len(running)} running"):
            sent.update({str(src): src.stat().st_mtime for _, src in files})

        idle = time.time() - last_busy
        if q.get("shutdown") and not running:
            terminate_this_pod("queue says shutdown")
            return 0
        if idle > a.idle_hours * 3600:
            terminate_this_pod(f"idle for {a.idle_hours} h")
            return 0
        if time.time() - start > a.max_hours * 3600:
            terminate_this_pod(f"--max-hours {a.max_hours} reached")
            return 0
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
