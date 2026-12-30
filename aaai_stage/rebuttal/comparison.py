"""Number-comparison behaviour for the rebuttal models (does beta predict behaviour?).

Same benchmark and scoring rule as the paper's appendix (src.number_comparison,
modal_app/number_comparison_app.py): family fixed_gap_wide_sg_mg, answer_mode "number",
each candidate scored by its length-normalised log-likelihood after the prompt
(prompt tokenized with the tokenizer's default special tokens, candidate without), the
higher-scoring candidate is the prediction. All (task, candidate) sequences of all shot
settings go to the generator in one call, so vLLM schedules them with continuous batching.

    python -m rebuttal.comparison --model tiiuae/falcon-rw-1b --out results_rebuttal
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from rebuttal.engine import VLLM_ARCHITECTURES, HFGenerator, VLLMGenerator, architecture, dump_json, load_hf
from rebuttal.probe import slug


def build(tok, shots, exemplar_sets, family, answer_mode):
    from src.number_comparison import build_comparison_tasks

    seqs, n_cont, meta = [], [], []
    for n_shots in shots:
        for ex in (exemplar_sets if n_shots else exemplar_sets[:1]):
            for task in build_comparison_tasks([family], answer_mode=answer_mode, n_shots=n_shots,
                                               exemplar_set_id=ex):
                p = tok(task.prompt).input_ids
                for key, cand in task.candidates.items():
                    c = tok(cand, add_special_tokens=False).input_ids
                    seqs.append(p + c)
                    n_cont.append(len(c))
                    meta.append((n_shots, ex, task, key))
    return seqs, n_cont, meta


def summarize(meta, scores) -> dict:
    by_task: dict[tuple, dict] = defaultdict(dict)
    info = {}
    for (n_shots, ex, task, key), s in zip(meta, scores):
        by_task[(n_shots, ex, task.task_id)][key] = s
        info[(n_shots, ex, task.task_id)] = task
    out: dict[str, dict] = {}
    for n_shots in sorted({k[0] for k in by_task}):
        rows = [(info[k], v) for k, v in by_task.items() if k[0] == n_shots]
        correct = np.array([max(v, key=v.get) == t.correct_key for t, v in rows], float)
        gaps = np.array([t.gap for t, _ in rows])
        groups = np.array([t.group for t, _ in rows])
        out[str(n_shots)] = {
            "accuracy": float(correct.mean()), "n": int(len(rows)),
            "by_group": {str(g): float(correct[groups == g].mean()) for g in sorted(set(groups))},
            "small_gap_1_5": float(correct[gaps <= 5].mean()), "medium_gap_6_10": float(correct[gaps > 5].mean()),
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--shots", default="0,1,2,3,4")
    p.add_argument("--exemplar-sets", default="0,1,2")
    p.add_argument("--family", default="fixed_gap_wide_sg_mg")
    p.add_argument("--answer-mode", default="number")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--gpu-mem", type=float, default=0.85)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--device-map", default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--slow-tokenizer", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out", default="results_rebuttal")
    a = p.parse_args(argv)
    out = Path(a.out) / "comparison" / f"{slug(a.model, a.revision)}.json"
    if out.exists():
        print(f"[comparison] {out} exists, skipping")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision, use_fast=not a.slow_tokenizer,
                                        trust_remote_code=a.trust_remote_code)
    backend = a.backend
    if backend == "auto":
        backend = "vllm" if architecture(a.model, a.revision, a.trust_remote_code) in VLLM_ARCHITECTURES else "hf"
    t0 = time.time()
    seqs, n_cont, meta = build(tok, [int(x) for x in a.shots.split(",")],
                               [int(x) for x in a.exemplar_sets.split(",")], a.family, a.answer_mode)
    gen = None
    if backend == "vllm":
        try:
            gen = VLLMGenerator(a.model, a.revision, tokenizer=tok, dtype=a.dtype,
                                trust_remote_code=a.trust_remote_code, gpu_memory_utilization=a.gpu_mem,
                                tensor_parallel_size=a.tp, max_model_len=max(len(s) for s in seqs) + 8,
                                # vllm 0.11 prompt_logprobs crash with prefix caching ("size of tensor a
                                # must match tensor b"); cached prefixes would also lack logprobs
                                enable_prefix_caching=False)
        except Exception as exc:  # noqa: BLE001 -- architecture vLLM cannot load
            print(f"[comparison] vLLM failed ({exc}); scoring with HF instead", flush=True)
            backend = "hf"
    if gen is None:
        model = load_hf(a.model, a.revision, dtype=a.dtype, trust_remote_code=a.trust_remote_code,
                        device_map=a.device_map)
        gen = HFGenerator(model, tok, next(model.parameters()).device, a.batch)
    total = gen.continuation_logprobs(seqs, n_cont)
    scores = [t / max(1, k) for t, k in zip(total, n_cont)]
    res = {"model": a.model, "revision": a.revision, "backend": backend, "family": a.family,
           "answer_mode": a.answer_mode, "n_sequences": len(seqs), "seconds": time.time() - t0,
           "shots": summarize(meta, scores)}
    dump_json(res, out)
    print(json.dumps({k: v["accuracy"] for k, v in res["shots"].items()}), f"({res['seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
