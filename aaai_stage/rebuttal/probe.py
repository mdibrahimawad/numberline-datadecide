"""Number-line probe for the rebuttal runs: correct-output filter on vLLM, hidden states on HF.

Two protocols, both reproducing existing definitions rather than inventing new ones:

  paper   the submission's protocol (src.geometry): four groups around 10, 100, 1000,
          10000, k = 40 accepted prompts per group, joint layer selected on seeds 42-44
          (median over seeds of sqrt(EV * |rho|)), metrics reported on seeds 45-47.
          Conditions: num_ind, num_paired, num_tokmatch, let_ind, let_paired, related
          (the paper's prompt builders) and let_fixedlen (letter targets whose token count
          is the same in every magnitude group: if letter "ordering" is a token-count
          artefact it must vanish here, while num_tokmatch keeps magnitude at fixed length).
  fine    the DataDecide E06 protocol (rebuttal.fine_protocol): 10 groups a third of a
          decade apart, 9 gaps, k = 100, seeds 45-47.

Stages (`run` does both; with --backend vllm the filter runs in a child process so its GPU
memory is released before the HF model loads):

  filter  build every seed x condition's prompts, then repeat: send all pending slots to the
          generator in one call (continuous batching), keep slots whose greedy output is the
          target, resample the rest from the same group (at most 100 candidates per slot).
  extract HF forward pass over the accepted prompts (equal-length batches, no padding), PCA
          per layer, spacing fits, layer selection, summaries, per-prompt PC scores.

Deviation from the serial reference code: replacement candidates are drawn in batched rounds,
so the random stream (and hence the exact prompts) differs from src.geometry for the same
seed. The sampling distribution and acceptance rule are the same.

    python -m rebuttal.probe run --model tiiuae/falcon-rw-1b --protocol paper \
        --conditions num_ind,num_paired,let_ind,let_paired,related --out results_rebuttal/paper
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rebuttal import fine_protocol as fp
from rebuttal.engine import (FIRST_INTEGER, VLLM_ARCHITECTURES, HFGenerator, VLLMGenerator, architecture,
                             dump_json, last_token_states, load_hf)

MAX_CANDIDATES = 100
PAPER_CONDITIONS = {
    "num_ind": {},
    "num_paired": {"shared_context_control": True},
    "num_tokmatch": {"token_matched_control": True},
    "let_ind": {"data": "symbols", "symbol_control": "random"},
    "let_paired": {"data": "symbols", "symbol_control": "paired"},
    "related": {"data": "symbols", "symbol_control": "related"},
    "let_fixedlen": {"data": "symbols", "symbol_control": "random"},
}


def slug(model: str, revision: str | None) -> str:
    s = model.replace("/", "_")
    return f"{s}@{revision}" if revision else s


# --------------------------------------------------------------------------- #
# slots: one accepted prompt each, resampled until the model reproduces the target
# --------------------------------------------------------------------------- #

class PaperSlots:
    """Initial prompts and the replacement rule of src.geometry.collect_hidden_states for
    one (condition, seed)."""

    def __init__(self, cond: str, cfg, tokenizer, seed: int):
        from src import geometry as G

        self.G, self.cfg, self.tok, self.cond = G, cfg, tokenizer, cond
        self.rng = random.Random(seed)
        self.control = None
        if cfg.data == "symbols":
            prompts, self.control = G._build_symbol_control_prompts(cfg, tokenizer, self.rng)
            if cond == "let_fixedlen":
                prompts = self._fix_lengths(prompts)
        elif cfg.token_matched_control:
            prompts, self.control = G._build_token_matched_prompts(cfg, tokenizer, self.rng)
        elif cfg.shared_context_control:
            prompts, self.control = G._build_shared_context_prompts(cfg, self.rng)
        else:
            prompts, _ = G._build_prompts(cfg, self.rng)
        self.slots = []
        for g, plist in prompts.items():
            for j in range(cfg.k):
                s = {"g": int(g), "j": j, "prompt": plist[j], "tries": 0}
                if self.symbolic:
                    s["target"] = int(self.control["labels"][g][j])
                    s["text"] = self.control["targets"][g][j]
                else:
                    s["target"] = int(G.extract_target(plist[j], alphabetic=False))
                self.slots.append(s)

    @property
    def symbolic(self) -> bool:
        return self.control is not None and self.control["kind"] == "symbol_control"

    def _fix_lengths(self, prompts):
        """Same target token-count schedule in every group (drawn from the pooled numeral
        token counts), so token count carries no magnitude information."""
        c, G = self.control, self.G
        pooled = [n for g in self.cfg.groups for n in c["target_token_lengths"][g]]
        sched = [self.rng.choice(pooled) for _ in range(self.cfg.k)]
        for g in self.cfg.groups:
            for j in range(self.cfg.k):
                c["target_token_lengths"][g][j] = sched[j]
                c["targets"][g][j] = G._sample_symbol_for_tokens(self.tok, sched[j], self.rng, related=False)
                prompts[g][j] = G._format_numeral_prompt([*c["contexts"][g][j], c["targets"][g][j]])
        return prompts

    def resample(self, s: dict) -> None:
        G, cfg, c, rng = self.G, self.cfg, self.control, self.rng
        g, j = s["g"], s["j"]
        if c is None:
            extra, _ = G._build_prompts(replace(cfg, groups=(g,), k=cfg.k), rng)
            s["prompt"] = extra[g][0]
            s["target"] = int(G.extract_target(s["prompt"], alphabetic=False))
        elif c["kind"] == "token_matched":
            t = rng.choice(c["pools"][g][c["token_length_schedule"][j]])
            s["prompt"], s["target"] = G._format_numeral_prompt([*c["shared_contexts"][j], t]), int(t)
        elif c["kind"] == "shared_context":
            t = rng.choice(c["pools"][g])
            s["prompt"], s["target"] = G._format_numeral_prompt([*c["shared_contexts"][j], t]), int(t)
        else:  # symbol control: new target string of the same token count
            n_tok = c["target_token_lengths"][g][j]
            s["text"] = G._sample_symbol_for_tokens(self.tok, n_tok, rng, related=c["related"])
            ctx = c["contexts"][g][j] if c["mode"] == "paired" else [
                G._sample_symbol_for_tokens(self.tok, rng.randint(1, c["max_context_token_length"]), rng,
                                            related=c["related"])
                for _ in range(cfg.num_examples)]
            s["prompt"] = G._format_numeral_prompt([*ctx, s["text"]])


class FineSlots:
    def __init__(self, seed: int, k: int):
        self.rng = random.Random(seed)
        self.slots = []
        for g in range(fp.N_GROUPS):
            for j in range(k):
                p, n = fp.make_prompt(g, self.rng)
                self.slots.append({"g": g, "j": j, "prompt": p, "target": n, "tries": 0})

    def resample(self, s: dict) -> None:
        s["prompt"], s["target"] = fp.make_prompt(s["g"], self.rng)


def accepted(s: dict, response: str) -> bool:
    if "text" in s:
        return re.split(r"[,;=\r\n]", response, maxsplit=1)[0].strip() == s["text"]
    m = FIRST_INTEGER.search(response)
    return bool(m and int(m.group()) == int(s["target"]))


def max_new(s: dict) -> int:
    return max(8, len(s["text"].split()) + 2) if "text" in s else 8


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #

def geometry_cfg(args, cond: str, seed: int):
    from src.geometry import GeometryConfig

    return GeometryConfig(model_name=args.model, model_revision=args.revision, k=args.k, num_examples=3,
                          seed=seed, filter_correct=True, tokenizer_use_fast=not args.slow_tokenizer,
                          prepend_bos=args.prepend_bos, **PAPER_CONDITIONS[cond])


def load_tokenizer(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=not args.slow_tokenizer,
                                        trust_remote_code=args.trust_remote_code)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    return tok


def encode(args, tok, prompt: str) -> list[int]:
    from src.geometry import GeometryConfig, _tokenize_prompt

    cfg = GeometryConfig(model_name=args.model, prepend_bos=args.prepend_bos)
    return _tokenize_prompt(cfg, tok, prompt)["input_ids"][0].tolist()


def build_jobs(args, tok, skipped: dict | None = None) -> dict[str, object]:
    """A condition that cannot be built for this tokenizer (e.g. token-matched numerals when the
    tokenizer splits digits, so no token length is shared by all groups) is skipped and recorded
    in `skipped` instead of failing the whole model."""
    jobs = {}
    for seed in args.seeds:
        if args.protocol == "fine":
            jobs[f"fine|{seed}"] = FineSlots(seed, args.k)
        else:
            for cond in args.conditions:
                try:
                    jobs[f"{cond}|{seed}"] = PaperSlots(cond, geometry_cfg(args, cond, seed), tok, seed)
                except ValueError as e:
                    if skipped is not None and cond not in skipped:
                        print(f"[filter] {args.model}: condition {cond} skipped: {e}", flush=True)
                        skipped[cond] = str(e)
    return jobs


def run_filter(args, tok, gen) -> dict:
    t0 = time.time()
    skipped: dict[str, str] = {}
    jobs = build_jobs(args, tok, skipped)
    pending = [(key, s) for key, job in jobs.items() for s in job.slots]
    stats = {key: {"tried": 0, "accepted": 0, "failed_slots": 0, "examples": []} for key in jobs}
    rounds = 0
    while pending:
        rounds += 1
        outs = gen.greedy([encode(args, tok, s["prompt"]) for _, s in pending], [max_new(s) for _, s in pending])
        still = []
        for (key, s), out in zip(pending, outs):
            s["tries"] += 1
            st = stats[key]
            st["tried"] += 1
            if accepted(s, out):
                s["ok"] = True
                st["accepted"] += 1
            elif s["tries"] < MAX_CANDIDATES:
                if len(st["examples"]) < 3:
                    st["examples"].append({"prompt": s["prompt"], "response": out})
                jobs[key].resample(s)
                still.append((key, s))
            else:
                st["failed_slots"] += 1
        print(f"[filter] round {rounds}: {len(pending)} sent, {len(still)} still pending "
              f"({time.time() - t0:.0f}s)", flush=True)
        pending = still
    kept = {key: [{k: s[k] for k in ("g", "j", "prompt", "target", "text") if k in s}
                  for s in job.slots if s.get("ok")] for key, job in jobs.items()}
    return {"model": args.model, "revision": args.revision, "protocol": args.protocol,
            "backend": type(gen).__name__, "rounds": rounds, "seconds": time.time() - t0,
            "stats": stats, "accepted": kept, "skipped_conditions": skipped}


def paper_layer_metrics(states: np.ndarray, rows: list[dict]) -> tuple[dict, np.ndarray]:
    """Per-layer EV, |rho|, direct and log-linear beta (src.geometry definitions) and the
    top-5 PC scores."""
    from sklearn.decomposition import PCA

    from src.geometry import HiddenStateBundle, transform_and_score

    groups = sorted({r["g"] for r in rows})
    bundle = HiddenStateBundle(n_layers=states.shape[0])
    for l in range(states.shape[0]):
        bundle.states[l] = {g: [states[l, i] for i, r in enumerate(rows) if r["g"] == g] for g in groups}
        bundle.answers[l] = {g: [float(r["target"]) for r in rows if r["g"] == g] for g in groups}
    positions = np.arange(1, len(groups), dtype=float)
    direct, _ = transform_and_score(bundle, "PCA", 1, "direct", positions)
    log, _ = transform_and_score(bundle, "PCA", 1, "log", positions)
    order = [i for g in groups for i, r in enumerate(rows) if r["g"] == g]  # bundle order
    scores = np.zeros((states.shape[0], len(rows), fp.N_PCS), np.float16)
    out = {}
    for l in direct:
        out[l] = {"ev": direct[l].explained_variance, "rho": abs(direct[l].monotonicity),
                  "beta_direct": direct[l].compression_rate, "r2_direct": direct[l].compression_r2,
                  "beta_log": log[l].compression_rate, "r2_log": log[l].compression_r2}
        X = states[l][order]
        if float(np.ptp(X, axis=0).max()) > 0:
            sc = PCA(n_components=min(fp.N_PCS, *X.shape)).fit_transform(X)
            scores[l, :, :sc.shape[1]] = sc
    return out, scores


def _ci(v: np.ndarray) -> dict:
    from scipy.stats import t

    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
    sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    h = float(t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))) if len(v) > 1 else 0.0
    return {"mean": float(v.mean()), "std": sd, "ci95": [float(v.mean() - h), float(v.mean() + h)], "n": len(v)}


def summarize_paper(per_seed: dict[int, dict], sel_seeds, eval_seeds) -> dict:
    layers = sorted(set.intersection(*(set(per_seed[s]) for s in per_seed)))
    layers = [l for l in layers if l > 0 and all(np.isfinite(per_seed[s][l]["ev"]) for s in sel_seeds)]

    def med(key, l):
        return float(np.median([per_seed[s][l][key] for s in sel_seeds]))

    choose = {
        "joint": max(layers, key=lambda l: float(np.median(
            [np.sqrt(per_seed[s][l]["ev"] * per_seed[s][l]["rho"]) for s in sel_seeds]))),
        "variance_only": max(layers, key=lambda l: med("ev", l)),
        "rho_only": max(layers, key=lambda l: med("rho", l)),
    }
    keys = ("ev", "rho", "beta_direct", "r2_direct", "beta_log", "r2_log")
    report = {name: {"layer": int(l), **{k: _ci(np.array([per_seed[s][l][k] for s in eval_seeds], float))
                                          for k in keys}}
              for name, l in choose.items()}
    profile = {str(l): {k: _ci(np.array([per_seed[s][l][k] for s in eval_seeds], float))["mean"] for k in keys}
               for l in layers}
    return {"selection_seeds": list(sel_seeds), "evaluation_seeds": list(eval_seeds), "report": report,
            "eval_profile": profile}


def run_extract(args, tok, model, filtered: dict, out_dir: Path) -> dict:
    t0 = time.time()
    by_cond: dict[str, dict[int, list[dict]]] = {}
    for key, rows in filtered["accepted"].items():
        cond, seed = key.split("|")
        by_cond.setdefault(cond, {})[int(seed)] = rows
    result = {"model": args.model, "revision": args.revision, "protocol": args.protocol,
              "filter": {k: {kk: v[kk] for kk in ("tried", "accepted", "failed_slots")}
                         for k, v in filtered["stats"].items()},
              "skipped_conditions": filtered.get("skipped_conditions", {}),
              "conditions": {}}
    arrays = {}
    for cond, seeds in by_cond.items():
        per_seed, fine_rows = {}, []
        for seed, rows in sorted(seeds.items()):
            ids = [encode(args, tok, r["prompt"]) for r in rows]
            states = last_token_states(model, ids, args.batch)
            targets = np.array([r["target"] for r in rows], float)
            groups = np.array([r["g"] for r in rows])
            if args.protocol == "fine":
                layers, scores = {}, np.zeros((states.shape[0], len(rows), fp.N_PCS), np.float16)
                for l in range(states.shape[0]):
                    m, sc, _ = fp.layer_metrics(states[l], targets, groups)
                    layers[l] = m
                    scores[l, :, :sc.shape[1]] = sc
                fine_rows.append({"seed": seed, "layers": {str(l): m for l, m in layers.items()}})
            else:
                per_seed[seed], scores = paper_layer_metrics(states, rows)
                order = [i for g in sorted(set(groups)) for i in np.flatnonzero(groups == g)]
                targets, groups = targets[order], groups[order]
                rows = [rows[i] for i in order]
            arrays[f"{cond}_seed{seed}_pc_scores"] = scores
            arrays[f"{cond}_seed{seed}_targets"] = targets
            arrays[f"{cond}_seed{seed}_groups"] = groups
            arrays[f"{cond}_seed{seed}_prompt_token_counts"] = np.array([len(i) for i in ids])
            if "text" in rows[0]:
                arrays[f"{cond}_seed{seed}_texts"] = np.array([r["text"] for r in rows])
            print(f"[extract] {cond} seed {seed}: {len(rows)} prompts, {states.shape[0]} layers "
                  f"({time.time() - t0:.0f}s)", flush=True)
        if args.protocol == "fine":
            sel = fp.select_joint_layer([{int(l): (m["ev"], m["rho"]) for l, m in r["layers"].items()
                                          if int(l) > 0 and np.isfinite(m["ev"])} for r in fine_rows])
            report = {}
            for name, layer in [("selected_layer", sel["selected_layer"])] + \
                               [(f"layer_{l}", l) for l in args.report_layers]:
                if str(layer) not in fine_rows[0]["layers"]:
                    continue
                vals = [r["layers"][str(layer)] for r in fine_rows]
                report[name] = {"layer": int(layer), **{k: _ci(np.array([v.get(k, np.nan) for v in vals], float))
                                                        for k in ("beta_fine", "err_fine", "r2_fine", "beta_coarse",
                                                                  "err_coarse", "beta_cont", "r2_cont", "ev", "rho")}}
            result["conditions"][cond] = {"selection": sel, "report": report, "per_seed": fine_rows}
        else:
            sel = [s for s in args.seeds if s in args.selection_seeds and s in per_seed]
            ev = [s for s in args.seeds if s not in args.selection_seeds and s in per_seed]
            summ = summarize_paper(per_seed, sel or ev, ev or sel)
            summ["per_seed"] = {str(s): {str(l): m for l, m in v.items()} for s, v in per_seed.items()}
            result["conditions"][cond] = summ
    np.savez_compressed(out_dir / "arrays.npz", **arrays)
    result["seconds_extract"] = time.time() - t0
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["run", "filter", "extract"])
    p.add_argument("--model", required=True)
    p.add_argument("--revision")
    p.add_argument("--protocol", choices=["paper", "fine"], default="paper")
    p.add_argument("--conditions", default="num_ind,num_paired,let_ind,let_paired,related")
    p.add_argument("--seeds", default=None, help="default: 42-47 (paper) or 45-47 (fine)")
    p.add_argument("--selection-seeds", default="42,43,44")
    p.add_argument("--k", type=int, default=None, help="default: 40 (paper) or 100 (fine)")
    p.add_argument("--report-layers", default="", help="extra layers to report (fine protocol)")
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    p.add_argument("--tp", type=int, default=1, help="vLLM tensor parallel size")
    p.add_argument("--device-map", default=None, help="HF device_map, e.g. auto for multi-GPU")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--slow-tokenizer", action="store_true", help="OpenLLaMA: use_fast=False")
    p.add_argument("--prepend-bos", action="store_true", help="OpenLLaMA: explicit BOS")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out", default="results_rebuttal")
    a = p.parse_args(argv)
    a.conditions = [c for c in a.conditions.split(",") if c]
    bad = set(a.conditions) - set(PAPER_CONDITIONS)
    if bad and a.protocol == "paper":
        p.error(f"unknown conditions {sorted(bad)}")
    a.seeds = [int(s) for s in (a.seeds or ("42,43,44,45,46,47" if a.protocol == "paper" else "45,46,47")).split(",")]
    a.selection_seeds = [int(s) for s in a.selection_seeds.split(",")]
    a.k = a.k or (40 if a.protocol == "paper" else 100)
    a.report_layers = [int(x) for x in a.report_layers.split(",") if x]
    return a


def main(argv=None) -> int:
    args = parse(argv)
    out_dir = Path(args.out) / args.protocol / slug(args.model, args.revision)
    out_dir.mkdir(parents=True, exist_ok=True)
    filt_path, res_path = out_dir / "filtered.json", out_dir / "result.json"
    if args.stage == "run" and res_path.exists():
        print(f"[probe] {res_path} exists, skipping", flush=True)
        return 0
    backend = args.backend
    if backend == "auto":
        arch = architecture(args.model, args.revision, args.trust_remote_code)
        backend = "vllm" if arch in VLLM_ARCHITECTURES else "hf"
        print(f"[probe] {args.model}: {arch} -> {backend}", flush=True)
    tok = load_tokenizer(args)

    if args.stage == "filter" or (args.stage == "run" and not filt_path.exists() and backend == "vllm"):
        if args.stage == "run":  # child process, so vLLM's memory is gone before HF loads
            cmd = [sys.executable, "-m", "rebuttal.probe", "filter", *sys.argv[2:], "--backend", "vllm"] \
                if argv is None else None
            if cmd is None:
                raise RuntimeError("run with --backend vllm needs the command line entry point")
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as exc:  # e.g. architecture vLLM cannot load
                print(f"[probe] vLLM filter failed ({exc}); filtering with HF instead", flush=True)
        else:
            gen = VLLMGenerator(args.model, args.revision, tokenizer=tok, dtype=args.dtype,
                                trust_remote_code=args.trust_remote_code, gpu_memory_utilization=args.gpu_mem,
                                tensor_parallel_size=args.tp)
            dump_json(run_filter(args, tok, gen), filt_path)
            gen.close()
            return 0
    if args.stage == "filter":
        return 0

    model = load_hf(args.model, args.revision, dtype=args.dtype, trust_remote_code=args.trust_remote_code,
                    device_map=args.device_map)
    if not filt_path.exists():  # hf backend: filter with the same model
        dump_json(run_filter(args, tok, HFGenerator(model, tok, next(model.parameters()).device, args.batch)),
                  filt_path)
    result = run_extract(args, tok, model, json.loads(filt_path.read_text()), out_dir)
    dump_json(result, res_path)
    print(f"[probe] wrote {res_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
