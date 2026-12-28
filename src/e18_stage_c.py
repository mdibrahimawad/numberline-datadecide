"""E18 Stage C: is the code effect on β tied to the code-like copy prompt? (no training)

Three measurements per model, each the standard β protocol (10 bands × 100 prompts × prompt seeds 45-47,
robust β = inside-length bands 1,2,4,5,7,8, mean of layers 5-11 scaled by depth, median over prompt seeds)
with one change each:

    prose   copy prompt in plain English  "c1 is c1. c2 is c2. c3 is c3. n is"     (copy filter on)
    arrow   copy list without '=' or ','  "c1 -> c1\\nc2 -> c2\\nc3 -> c3\\nn ->"   (copy filter on)
    eqnf    the standard prompt "c1=c1,c2=c2,c3=c3,n=" with NO copy filter: the same 1000 prompts
            per prompt seed for every model, so prompt selection cannot differ between models

Models: the 30 Stage A1 models (dolma1_7 vs no-code, 5 sizes × 3 training seeds, matched steps) and the
25 DataDecide 1B recipes (seed default, final step). Pre-registration: experiments/E18_code_causes/PREREG_C.md.

    python -m src.e18_stage_c run --models a1 --device cuda
    python -m src.e18_stage_c run --models all25 --device cuda
    python -m src.e18_stage_c report
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.e18_stage_a import OUT, PROMPT_SEEDS, jobs as a1_jobs, robust_beta

CONDITIONS = {"prose": ("prose", True), "arrow": ("arrow", True), "eqnf": ("eq", False)}
C3 = {"eqsp": ("eqsp", True), "eqnl": ("eqnl", True), "colon": ("colon", True), "equals": ("equals", True)}
C4 = {k: (k, True) for k in ("json", "csv", "latex", "pyctx", "prosectx")}
E19 = {k: (k, True) for k in ("eqsemi", "eqlastsp", "eqword")}
ALL_CONDITIONS = {**CONDITIONS, **C3, **C4, **E19}
C3_SIZES = ("300M", "750M", "1B")
FINAL_1B = "step69369-seed-default"
BETA_DIR = Path(__file__).resolve().parent.parent / "results" / "beta_fine" / FINAL_1B


def model_jobs(which: str) -> list[dict]:
    if which == "a1":
        return a1_jobs("a1")
    if which == "c4":
        return model_jobs("c3")
    if which == "e19":  # E19 comma gate, A1 pairs at 300M, 750M, 1B
        return [j for j in a1_jobs("a1") if j["size"] in C3_SIZES]
    if which == "e19r":  # E19 comma gate, the 25 recipes
        return model_jobs("all25")
    if which == "c3":  # A1 pairs at 300M, 750M, 1B, then the 25 recipes
        return [j for j in a1_jobs("a1") if j["size"] in C3_SIZES] + model_jobs("all25")
    recipes = sorted(p.stem for p in BETA_DIR.glob("*.npz"))
    return [{"name": f"{r}__1B__default", "repo": f"allenai/DataDecide-{r}-1B", "recipe": r, "size": "1B",
             "train_seed": "default", "revision": FINAL_1B, "step": 69369} for r in recipes]


def run(which: str, device: str, batch: int, conditions=None, shard=(0, 1)) -> None:
    from src.beta_fine import run_model
    from src.geometry import GeometryConfig, _load_model, _resolve_device

    for i, j in enumerate(model_jobs(which)):
        if i % shard[1] != shard[0]:
            continue
        conds = conditions or {"c3": C3, "c4": C4, "e19": E19, "e19r": E19}.get(which, CONDITIONS)
        todo = [c for c in conds if not (OUT / "c" / c / f"{j['name']}.npz").exists()]
        if not todo:
            continue
        print(f"[e18c] {i + 1} {j['name']} @ {j['revision']}: {todo}", flush=True)
        cfg = GeometryConfig(model_name=j["repo"], model_revision=j["revision"], device=device, dtype="float32")
        mt = _load_model(cfg, _resolve_device(device), None)
        for c in todo:
            fmt, filt = ALL_CONDITIONS[c]
            folder = OUT / "c" / c
            folder.mkdir(parents=True, exist_ok=True)
            payload, arrays = run_model(j["repo"], j["revision"], seeds=list(PROMPT_SEEDS), k=100, batch=batch,
                                        max_new=8, max_candidates=100, device=device, dtype="float32",
                                        old_layer=None, fmt=fmt, copy_filter=filt, model_and_tokenizer=mt)
            tmp = folder / f"{j['name']}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            (folder / f"{j['name']}.json").write_text(json.dumps(
                {**j, "condition": c, "format": fmt, "copy_filter": filt, "seconds": payload["seconds"],
                 "filter": payload["filter"]}))
            tmp.rename(folder / f"{j['name']}.npz")
        del mt


def _sign(v: list[float]) -> dict:
    from scipy.stats import binomtest

    v = np.asarray(v, float)
    k = int((v > 0).sum())
    return {"n": int(len(v)), "positive": k,
            "p_one_sided": float(binomtest(k, len(v), 0.5, alternative="greater").pvalue) if len(v) else None}


def _pairs(rows: dict) -> dict:
    out = {}
    for j in a1_jobs("a1"):
        out.setdefault((j["size"], j["train_seed"]), {})[j["recipe"]] = rows.get(j["name"])
    return {f"{s}|{t}": v["dolma1_7"] - v["dolma1_7-no-code"] for (s, t), v in out.items()
            if v.get("dolma1_7") is not None and v.get("dolma1_7-no-code") is not None}


def _corr_block(beta: dict, ref: dict) -> dict:
    """25 recipes: r with code share, partial on code share, 18 zero-code recipes, r with standard β."""
    from src.e16_analysis import _family_and_code

    _, code = _family_and_code()
    rs = sorted(r for r in beta if r in code and r in ref)
    if len(rs) < 5:
        return {"n": len(rs)}
    b = np.log10([beta[r] for r in rs])
    c = np.array([code[r] for r in rs])
    s = np.log10([ref[r] for r in rs])
    zero = c == 0
    r = lambda x, y: float(np.corrcoef(x, y)[0, 1])  # noqa: E731
    from src.e18_stage_a import recipe_alpha

    al = recipe_alpha()
    alpha = {}
    for k in ("alpha_ols", "alpha_mle"):
        a = np.array([al[x][k] for x in rs])
        alpha[k] = {"all": r(a, b), "zero_code": r(a[zero], b[zero]) if zero.sum() > 3 else None}
    return {"n": len(rs), "r_code_share": r(c, b), "r_standard_beta": r(s, b), "r_alpha": alpha,
            "r_standard_beta_zero_code": r(s[zero], b[zero]) if zero.sum() > 3 else None,
            "median_beta_code": float(np.median(10 ** b[~zero])), "median_beta_no_code": float(np.median(10 ** b[zero])),
            "beta": {k: float(beta[k]) for k in rs}}


def report() -> dict:
    res: dict = {}
    std_a1 = {p.stem: robust_beta(p)["beta"] for p in (OUT / "a1").glob("*.npz") if ".tmp" not in p.name}
    std_25 = {p.stem: robust_beta(p)["beta"] for p in BETA_DIR.glob("*.npz")}
    res["standard"] = {"a1_pairs": _pairs(std_a1), "a1_sign": _sign(list(_pairs(std_a1).values()))}
    for c in ALL_CONDITIONS:
        if not (OUT / "c" / c).exists():
            continue
        rows = {p.stem: robust_beta(p)["beta"] for p in (OUT / "c" / c).glob("*.npz") if ".tmp" not in p.name}
        pairs = _pairs(rows)
        by_size: dict = {}
        for k, d in pairs.items():
            by_size.setdefault(k.split("|")[0], []).append(d)
        b25 = {n.split("__")[0]: v for n, v in rows.items() if n.endswith("__1B__default")}
        keep = {}
        for n in rows:
            meta = json.loads((OUT / "c" / c / f"{n}.json").read_text())
            keep[n] = sum(st["accepted"] for f in meta["filter"].values() for st in f.values())
        res[c] = {"a1_pairs": pairs, "a1_sign": _sign(list(pairs.values())),
                  "a1_by_size": {s: {"diffs": v, "n_positive": int(sum(x > 0 for x in v))} for s, v in by_size.items()},
                  "gap_ratio_vs_standard": {k: pairs[k] / res["standard"]["a1_pairs"][k] for k in pairs
                                            if k in res["standard"]["a1_pairs"]},
                  "all25": _corr_block(b25, std_25), "prompts_kept": keep}
    (OUT / "c_report.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report"))
    ap.add_argument("--models", default="a1", choices=("a1", "all25", "c3", "c4", "e19", "e19r"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th model starting at i (parallel GPUs)")
    a = ap.parse_args(argv)
    if a.step == "run":
        run(a.models, a.device, a.batch, shard=tuple(int(x) for x in a.shard.split("/")))
    else:
        res = report()
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("prompts_kept",)} for k, v in res.items()},
                         indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
