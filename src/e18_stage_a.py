"""E18 Stage A: does removing code lower β at every model size, in every training run (A1), and
when during training does the gap appear (A2)? See experiments/E18_code_causes/PREREG_A1_A2.md.

    python -m src.e18_stage_a jobs  --part a1                  # list the jobs
    python -m src.e18_stage_a run   --part a1                  # measure (resumable; CPU ok)
    python -m src.e18_stage_a report                            # robust β table + tests

Needs the model environment (torch, transformers==4.49, ai2-olmo==0.6.0).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "e18"
RECIPES = ("dolma1_7", "dolma1_7-no-code")
SIZES = ("60M", "150M", "300M", "750M", "1B")
PROMPT_SEEDS = (45, 46, 47)
INSIDE_GROUPS = (1, 2, 4, 5, 7, 8)
A2_SIZE = "150M"
A2_N_CHECKPOINTS = 8


def layer_range(n_layers: int) -> range:
    """Layers 5-11 of a 16-layer model, scaled by depth (12 layers -> 4..8); index 0 = embeddings."""
    return range(round(5 * n_layers / 16), round(11 * n_layers / 16) + 1)


def _steps(repo: str) -> dict[str, list[int]]:
    from huggingface_hub import list_repo_refs

    out: dict[str, list[int]] = {}
    for b in list_repo_refs(repo).branches:
        m = re.fullmatch(r"step(\d+)-seed-(.+)", b.name)
        if m:
            out.setdefault(m.group(2), []).append(int(m.group(1)))
    return {k: sorted(v) for k, v in out.items()}


def train_seeds(size: str) -> tuple[str, ...]:
    return ("default", "large-aux-2", "large-aux-3") if size == "1B" else ("default", "small-aux-2", "small-aux-3")


def jobs(part: str) -> list[dict]:
    out = []
    if part == "a1":
        for size in SIZES:
            steps = {rec: _steps(f"allenai/DataDecide-{rec}-{size}") for rec in RECIPES}
            for rec in RECIPES:
                repo = f"allenai/DataDecide-{rec}-{size}"
                for ts in train_seeds(size):
                    # the latest step both recipes have for this training seed (a matched pair)
                    common = set(steps[RECIPES[0]][ts]).intersection(steps[RECIPES[1]][ts])
                    step = max(common)
                    out.append({"name": f"{rec}__{size}__{ts}", "repo": repo, "recipe": rec, "size": size,
                                "train_seed": ts, "revision": f"step{step}-seed-{ts}", "step": step})
    elif part == "a2":
        for rec in RECIPES:
            repo = f"allenai/DataDecide-{rec}-{A2_SIZE}"
            st = sorted(set(_steps(f"allenai/DataDecide-{RECIPES[0]}-{A2_SIZE}")["default"]).intersection(
                _steps(f"allenai/DataDecide-{RECIPES[1]}-{A2_SIZE}")["default"]))
            final = st[-1]
            # checkpoints nearest to 1/8, 2/8, ..., 8/8 of training
            picks = sorted({min(st, key=lambda s: abs(s - final * i / A2_N_CHECKPOINTS))
                            for i in range(1, A2_N_CHECKPOINTS + 1)})
            for step in picks:
                out.append({"name": f"{rec}__{A2_SIZE}__default__step{step}", "repo": repo, "recipe": rec,
                            "size": A2_SIZE, "train_seed": "default", "revision": f"step{step}-seed-default",
                            "step": step, "final_step": final})
    return out


def robust_beta(npz: Path) -> dict:
    from src.beta_fine import fit_continuous

    d = np.load(npz)
    n_layers = d[f"seed{PROMPT_SEEDS[0]}_pc_scores"].shape[0] - 1
    layers = layer_range(n_layers)
    per = []
    for s in PROMPT_SEEDS:
        g, t = d[f"seed{s}_groups"], d[f"seed{s}_targets"]
        k = np.isin(g, INSIDE_GROUPS)
        u = np.log10(t[k]) - 1
        per.append(float(np.mean([fit_continuous(u, d[f"seed{s}_pc_scores"][l, k, 0].astype(float))[0]
                                  for l in layers])))
    return {"beta": float(np.median(per)), "beta_prompt_seeds": per, "layers": [layers.start, layers.stop - 1]}


def run(part: str, device: str, batch: int) -> None:
    from src.beta_fine import run_model

    folder = OUT / part
    folder.mkdir(parents=True, exist_ok=True)
    todo = jobs(part)
    for i, j in enumerate(todo):
        npz = folder / f"{j['name']}.npz"
        if npz.exists():
            continue
        # the 1B seed-default final checkpoints were measured in E06 with this exact protocol
        old = REPO / "results/beta_fine/step69369-seed-default" / f"{j['recipe']}.npz"
        if (part == "a1" and j["size"] == "1B" and j["train_seed"] == "default"
                and j["revision"] == "step69369-seed-default" and old.exists()):
            npz.write_bytes(old.read_bytes())
            (folder / f"{j['name']}.json").write_text(json.dumps({**j, "source": "E06"}))
            continue
        print(f"[e18] {i + 1}/{len(todo)} {j['name']} @ {j['revision']}", flush=True)
        payload, arrays = run_model(j["repo"], j["revision"], seeds=list(PROMPT_SEEDS), k=100, batch=batch,
                                    max_new=8, max_candidates=100, device=device, dtype="float32",
                                    old_layer=None)
        tmp = folder / f"{j['name']}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        (folder / f"{j['name']}.json").write_text(json.dumps({**j, "seconds": payload["seconds"],
                                                              "filter": payload["filter"]}))
        tmp.rename(npz)


def report() -> dict:
    rows = []
    for part in ("a1", "a2"):
        for npz in sorted((OUT / part).glob("*.npz")):
            if npz.name.endswith(".tmp.npz"):
                continue
            meta = json.loads(npz.with_suffix(".json").read_text())
            rows.append({**{k: meta[k] for k in ("name", "recipe", "size", "train_seed", "step")},
                         "part": part, **robust_beta(npz)})
    res: dict = {"rows": rows}
    a1 = [r for r in rows if r["part"] == "a1"]
    pairs = {}
    for r in a1:
        pairs.setdefault((r["size"], r["train_seed"]), {})[r["recipe"]] = r["beta"]
    diffs = {f"{s}|{t}": v["dolma1_7"] - v["dolma1_7-no-code"] for (s, t), v in pairs.items() if len(v) == 2}
    res["a1_diffs"] = diffs
    by_size = {}
    for key, dlt in diffs.items():
        by_size.setdefault(key.split("|")[0], []).append(dlt)
    res["a1_by_size"] = {s: {"diffs": v, "mean": float(np.mean(v)), "n_positive": int(sum(x > 0 for x in v))}
                         for s, v in by_size.items()}
    allv = np.array(list(diffs.values()))
    if len(allv):
        from scipy.stats import binomtest
        res["a1_sign_test"] = {"n": int(len(allv)), "positive": int((allv > 0).sum()),
                               "p_one_sided": float(binomtest(int((allv > 0).sum()), len(allv), 0.5,
                                                              alternative="greater").pvalue)}
    res["alpha"] = recipe_alpha()
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    return res


def recipe_alpha() -> dict:
    """α of each recipe's training data (exact seed-2 100B counts, E04): reported next to every β change."""
    import csv

    out = {}
    for row in csv.DictReader(open(REPO / "results/corpus_alpha_datadecide/alpha_seed2.csv")):
        out[row["recipe"]] = {"alpha_ols": float(row["alpha_ols"]), "alpha_mle": float(row["alpha_mle"])}
    a, b = out.get(RECIPES[0]), out.get(RECIPES[1])
    if a and b:
        out["delta_code_minus_nocode"] = {k: a[k] - b[k] for k in a}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("jobs", "run", "report"))
    ap.add_argument("--part", default="a1", choices=("a1", "a2"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    if a.step == "jobs":
        for j in jobs(a.part):
            print(j["name"], j["revision"])
    elif a.step == "run":
        run(a.part, a.device, a.batch)
    else:
        res = report()
        print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
