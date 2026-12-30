"""Rebuttal experiments, split into one shard per pod so the pods run in parallel.

Each shard is a list of shell commands run in order on its pod (`python -m rebuttal.jobs run
<shard>`). Every command skips work whose output already exists, so a rerun resumes. When
the shard is done the runner writes /workspace/out/DONE; the laptop then pulls the results
and deletes the pod (rebuttal/launch.sh watch). The pod's own deadline is the backstop.

  R1 dd_ckpt     FoZw: beta during training. DataDecide 25 recipes x 6 checkpoints (E06 protocol).
  R2 dd_seeds    VRQv/a1nj: training-seed noise. DataDecide 25 recipes x 2 extra training seeds,
                 plus number-comparison behaviour of the 25 final models (a1nj, AI review).
  R3/R4 new      H7EL/VRQv/AI review: out-of-sample corpora, FineWeb ablation suite (8 models, same
                 architecture/tokenizer/350B tokens; paper protocol with controls + E06 protocol).
                 a1nj Q4: what orders the non-numeral controls? Letters with the token count held
                 equal across groups vs token-matched numerals, on the 5 ambiguous models + 3 refs.
  R5/R6 paper    a1nj Q3 / AI review: 10-group (9-gap) beta on the paper's models at their frozen
                 layer; number comparison on the paper's and the FineWeb models.
  R6 k2          the same two runs for LLM360/K2 (65B) on a 2-GPU pod.

    python -m rebuttal.jobs list
    python -m rebuttal.jobs show paper
    python -m rebuttal.jobs run paper        # on the pod
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

OUT = "/workspace/out"
VLLM = "/workspace/venv-vllm/bin/python"
OLMO = "/workspace/venv-olmo/bin/python"
NL = "/workspace/nl"  # this repository
DD = "/workspace/dd"  # numberline-datadecide @ 99e3921

# (HF id, revision, python env, extra flags, paper frozen layer L* from Table 2)
PAPER_MODELS = [
    ("tiiuae/falcon-rw-1b", None, OLMO, "--trust-remote-code", 8),
    ("tiiuae/falcon-rw-7b", None, OLMO, "--trust-remote-code", 16),
    ("togethercomputer/RedPajama-INCITE-Base-3B-v1", None, VLLM, "", 16),
    ("togethercomputer/RedPajama-INCITE-7B-Base", None, VLLM, "", 11),
    ("openlm-research/open_llama_3b", None, VLLM, "--slow-tokenizer --prepend-bos", 9),
    ("openlm-research/open_llama_7b", None, VLLM, "--slow-tokenizer --prepend-bos", 7),
    ("openlm-research/open_llama_13b", None, VLLM, "--slow-tokenizer --prepend-bos", 5),
    ("allenai/OLMo-7B", "step452000-tokens2000B", OLMO, "--trust-remote-code", 20),
    ("allenai/OLMo-7B-Twin-2T", None, OLMO, "--trust-remote-code", 13),
    ("bigcode/starcoderbase-1b", None, VLLM, "", 12),
    ("bigcode/starcoderbase-3b", None, VLLM, "", 14),
    ("bigcode/starcoderbase-7b", None, VLLM, "", 14),
    ("bigcode/starcoderbase", None, VLLM, "", 12),
    ("LLM360/Amber", None, VLLM, "", 4),
    ("LLM360/Crystal", None, OLMO, "--trust-remote-code", 7),
    ("allenai/Olmo-3-1125-32B", None, VLLM, "", 26),
    ("KnutJaegersberg/btlm-3b-8k-base", None, OLMO, "--trust-remote-code", 14),
    ("llm-jp/llm-jp-3-1.8b", None, VLLM, "", 6),
    ("llm-jp/llm-jp-3-3.7b", None, VLLM, "", 5),
    ("llm-jp/llm-jp-3-7.2b", None, VLLM, "", 13),
    ("llm-jp/llm-jp-3-13b", None, VLLM, "", 19),
]
K2 = ("LLM360/K2", None, VLLM, "--tp 2 --device-map auto", 13)
AMBIGUOUS = ["bigcode/starcoderbase-1b", "bigcode/starcoderbase-3b", "bigcode/starcoderbase-7b",
             "bigcode/starcoderbase", "allenai/Olmo-3-1125-32B"]
REFERENCES = ["tiiuae/falcon-rw-1b", "openlm-research/open_llama_7b", "LLM360/Amber"]
FINEWEB = [f"HuggingFaceFW/ablation-model-{c}" for c in
           ("fineweb-v1", "fineweb-edu", "c4", "dolma-v1_6", "refinedweb", "slimpajama", "the-pile", "redpajama2")]

DD_CKPT_STEPS = [2500, 5000, 7500, 17500, 35000, 52500]  # final step 69369 is E06
DD_SEEDS = ["seed-large-aux-2", "seed-large-aux-3"]       # only aux seeds trained to step 69369


def _paper(model):
    return next(m for m in PAPER_MODELS + [K2] if m[0] == model)


def probe(model, protocol, conditions=None, report_layer=None) -> str:
    hf, rev, py, flags, layer = _paper(model) if model in {m[0] for m in PAPER_MODELS + [K2]} \
        else (model, None, VLLM, "", None)
    cmd = f"cd {NL} && {py} -m rebuttal.probe run --model {hf} --protocol {protocol} --out {OUT} {flags}"
    if rev:
        cmd += f" --revision {rev}"
    if conditions:
        cmd += f" --conditions {conditions}"
    if protocol == "fine" and (report_layer or layer):
        cmd += f" --report-layers {report_layer or layer}"
    return cmd


BIG = ("13b", "32B")  # smaller HF scoring batch for >= 13B models (and starcoderbase 15.5B)


def comparison(model) -> str:
    hf, rev, py, flags, _ = _paper(model) if model in {m[0] for m in PAPER_MODELS + [K2]} \
        else (model, None, VLLM, "", None)
    flags = " ".join(f for f in shlex.split(flags) if f not in ("--prepend-bos",))
    cmd = f"cd {NL} && {py} -m rebuttal.comparison --model {hf} --out {OUT} {flags}"
    if model != K2[0]:
        # HF scoring: vllm 0.11 prompt_logprobs crashed on 1-GPU runs ("size of tensor a must match
        # tensor b", with or without prefix caching); K2 (TP=2) scored fine with vLLM
        big = any(k in hf for k in BIG) or hf == "bigcode/starcoderbase"
        cmd += " --backend hf" + (" --batch 16" if big else "")
    return cmd + (f" --revision {rev}" if rev else "")


def dd_fine(revision: str) -> str:
    return (f"cd {DD} && HF_HOME=/workspace/hf_cache {OLMO} -m runpod_jobs.beta --fine --revisions {revision} "
            f"--parallel 8 --prefetch 4 --out-root {OUT}/datadecide")


def dd_comparison() -> list[str]:
    import json

    recipes = json.loads(Path(__file__).with_name("datadecide_recipes.json").read_text())
    return [f"cd {NL} && {OLMO} -m rebuttal.comparison --model allenai/DataDecide-{r}-1B "
            f"--revision step69369-seed-default --dtype bfloat16 --backend hf --out {OUT}" for r in recipes]


SHARDS: dict[str, dict] = {
    "dd_ckpt": {"gpus": 1, "hours": 10, "envs": ["olmo"],
                "commands": [dd_fine(f"step{s}-seed-default") for s in DD_CKPT_STEPS]},
    "dd_seeds": {"gpus": 1, "hours": 10, "envs": ["olmo"],
                 "commands": [dd_fine(f"step69369-{s}") for s in DD_SEEDS] + dd_comparison()},
    "new": {"gpus": 1, "hours": 10, "envs": ["vllm", "olmo"],
            "commands": [probe(m, "paper", "num_ind,num_paired,let_ind,let_paired,related") for m in FINEWEB]
            + [probe(m, "fine") for m in FINEWEB]
            + [probe(m, "paper", "num_ind,num_tokmatch,let_ind,let_fixedlen") for m in AMBIGUOUS + REFERENCES]},
    "paper": {"gpus": 1, "hours": 12, "envs": ["vllm", "olmo"],
              "commands": [probe(m[0], "fine") for m in PAPER_MODELS]
              + [comparison(m[0]) for m in PAPER_MODELS] + [comparison(m) for m in FINEWEB]},
    "k2": {"gpus": 2, "hours": 4, "envs": ["vllm"],
           "commands": [probe(K2[0], "fine"), comparison(K2[0])]},
}


PREFETCH = """
import sys
from huggingface_hub import HfApi, snapshot_download
model, rev = sys.argv[1], sys.argv[2] or None
files = HfApi().list_repo_files(model, revision=rev)
weights = ["*.safetensors"] if any(f.endswith(".safetensors") for f in files) else ["*.bin"]
snapshot_download(model, revision=rev, max_workers=8,
                  allow_patterns=weights + ["*.json", "*.model", "*.txt", "*.py", "*.tiktoken", "tokenizer*"])
"""


def prefetch(cmd: str, log) -> subprocess.Popen | None:
    """Download the model of the next command in the background while the current one runs, so
    the GPU does not wait on downloads between jobs. DataDecide commands prefetch themselves."""
    argv = shlex.split(cmd.split("&&")[-1])
    if "--model" not in argv:
        return None
    model = argv[argv.index("--model") + 1]
    rev = argv[argv.index("--revision") + 1] if "--revision" in argv else ""
    py = next((p for p in (VLLM, OLMO) if Path(p).exists()), sys.executable)
    # default downloader: hf_transfer stalled near the end of files on these hosts and pre-allocates
    # the full size, so a resumed download from its partial file would be corrupt
    env = dict(os.environ, HF_HOME="/workspace/hf_cache")
    log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} prefetch {model} {rev}\n")
    p = subprocess.Popen([py, "-c", PREFETCH, model, rev], stdout=log, stderr=subprocess.STDOUT, env=env)
    p.model = model
    return p


def finish_prefetch(p: subprocess.Popen | None, log, grace: int = 30) -> None:
    """Give the prefetch `grace` seconds after the job ends; if it is still running, kill it and
    drop its partial files so the next job downloads cleanly itself (the GPU never waits long)."""
    if p is None or p.poll() is not None:
        return
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        repo = Path("/workspace/hf_cache/hub") / ("models--" + p.model.replace("/", "--")) / "blobs"
        for f in repo.glob("*.incomplete"):
            f.unlink(missing_ok=True)
        log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} prefetch of {p.model} killed after {grace}s grace\n")


def run(shard: str, jobs: list[int] | None = None, tag: str = "") -> int:
    """Run the shard's commands in order; `jobs` (1-based) picks a subset in the given order, e.g.
    another shard's remaining jobs on a pod that finished early. `tag` keeps its progress/DONE
    files apart from the pod's own shard."""
    out = Path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    name = shard + (f"_{tag}" if tag else "")
    log = out / f"jobs_{name}.log"
    failed = []
    cmds = SHARDS[shard]["commands"]
    order = list(jobs or range(1, len(cmds) + 1))
    pf_log = open(out / f"prefetch_{name}.log", "a", buffering=1)
    for k, i in enumerate(order):
        cmd = cmds[i - 1]
        nxt = None
        t0 = time.time()
        with open(log, "a") as f:
            f.write(f"\n=== [{i}/{len(cmds)}] {time.strftime('%Y-%m-%d %H:%M:%S')} {cmd}\n")
            f.flush()
            job = subprocess.Popen(["bash", "-lc", cmd], stdout=f, stderr=subprocess.STDOUT)
            try:  # finished jobs skip within seconds: prefetch only for a job that is really running
                rc = job.wait(timeout=10)
            except subprocess.TimeoutExpired:
                nxt = prefetch(cmds[order[k + 1] - 1], pf_log) if k + 1 < len(order) else None
                rc = job.wait()
            f.write(f"=== exit {rc} after {time.time() - t0:.0f}s\n")
        print(f"[jobs] {time.strftime('%H:%M:%S')} {i}: exit {rc} ({time.time() - t0:.0f}s) {cmd[:120]}", flush=True)
        if rc:
            failed.append(cmd)
        finish_prefetch(nxt, pf_log)
        (out / f"PROGRESS_{name}").write_text(f"{i}/{len(cmds)}\n")
    (out / ("FAILED" + (f"_{tag}" if tag else ""))).write_text("\n".join(failed) + "\n")
    (out / ("DONE" + (f"_{tag}" if tag else ""))).write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "show", "run"])
    ap.add_argument("shard", nargs="?")
    ap.add_argument("--jobs", help="1-based job numbers to run, in this order, e.g. 50-30,12")
    ap.add_argument("--tag", default="", help="suffix for this run's progress/DONE files")
    a = ap.parse_args(argv)
    if a.action == "list":
        for k, v in SHARDS.items():
            print(f"{k:9s} {v['gpus']} GPU  deadline {v['hours']:>2} h  {len(v['commands']):3d} jobs  envs {v['envs']}")
        return 0
    if a.shard not in SHARDS:
        ap.error(f"shard must be one of {list(SHARDS)}")
    if a.action == "show":
        print("\n".join(SHARDS[a.shard]["commands"]))
        return 0
    jobs = None
    if a.jobs:
        jobs = []
        for part in a.jobs.split(","):
            lo, _, hi = part.partition("-")
            lo, hi = int(lo), int(hi or lo)
            jobs += list(range(lo, hi + 1) if lo <= hi else range(lo, hi - 1, -1))
    return run(a.shard, jobs, a.tag)


if __name__ == "__main__":
    sys.exit(main())
