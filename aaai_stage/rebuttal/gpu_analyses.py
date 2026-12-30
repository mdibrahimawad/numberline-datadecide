"""Analyses of the rebuttal GPU runs (results_rebuttal/<shard>/), one section per experiment.

    .venv/bin/python -W ignore -m rebuttal.gpu_analyses [section ...]     # default: all available

  R3 fineweb   out-of-sample test: alpha (paper definition and matched alpha, both fixed before the
               runs) vs beta of the FineWeb ablation models (same architecture, tokenizer, 350B
               tokens; only the pretraining corpus differs). Counts exist for 6 of the 8 corpora.
  R4 letters   what orders the non-numeral controls: |rho| of numerals, letters, equal-length
               letters and token-matched numerals on the 5 ambiguous models + 3 references.
  layer        joint vs variance-only vs rho-only layer selection on held-out seeds.
  R5 paper     10-group (9-gap) beta on the paper's 22 models at their frozen layer L*: fit quality,
               seed spread, agreement with the paper's 3-gap beta, alpha-beta with the new beta.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results_rebuttal"
DD = ROOT / ".tmp/dd_ref/corpus_alpha_datadecide"  # numberline-datadecide @ 99e3921 results
# E11 probed groups (counts exist up to 10000)
GROUPS = [np.arange(1, 40), np.arange(80, 120), np.arange(980, 1020), np.arange(9980, 10001)]

# FineWeb ablation corpus -> count file (None: no counts available)
FINEWEB_COUNTS = {
    "c4": DD / "exact_100b_c4/counts_seed_2.csv",
    "fineweb-edu": DD / "exact_100b_fineweb-edu/counts_seed_2.csv",
    "dolma-v1_6": DD / "exact_100b_dolma1_6plus/counts_seed_2.csv",  # Dolma 1.6 + extras (closest)
    "refinedweb": ROOT / "results/refinedweb_full_modal/0_to_10000/counts_0_to_10000.csv",
    "slimpajama": ROOT / "results/corpus_alpha_extended/slimpajama-627b/counts_0_to_10000.csv",
    "the-pile": ROOT / "results/pile_uncopyrighted/0_to_10000/counts_0_to_10000.csv",  # uncopyrighted Pile
    "fineweb-v1": None,
    "redpajama2": None,
}


def counts(path: Path) -> np.ndarray:
    c = pd.read_csv(path)
    return c.set_index(c.columns[0])[c.columns[1]].reindex(range(0, 10001), fill_value=0).to_numpy(float)


def alpha_paper(c: np.ndarray) -> float:
    """Paper definition: OLS slope of log count on log n over n = 1..10000 with count > 0."""
    n = np.arange(1, 10001)
    keep = c[1:] > 0
    return float(np.polyfit(np.log(n[keep]), np.log(c[1:][keep]), 1)[0])


def alpha_matched(c: np.ndarray) -> float:
    """E11 definition: slope of log median count on log group centre, one point per probed group."""
    return float(np.polyfit([np.mean(np.log(g)) for g in GROUPS], [np.log(np.median(c[g])) for g in GROUPS], 1)[0])


def corr(x, y) -> str:
    r, p = pearsonr(x, y)
    s, q = spearmanr(x, y)
    return f"r={r:+.2f} (p={p:.3f})  rho={s:+.2f} (p={q:.3f})  n={len(x)}"


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def fineweb() -> None:
    print("== R3 FineWeb ablation models (out of sample)")
    rows = []
    for corpus, path in FINEWEB_COUNTS.items():
        slug = f"HuggingFaceFW_ablation-model-{corpus}"
        p = load(RES / f"new/paper/{slug}/result.json")
        f = load(RES / f"new/fine/{slug}/result.json")
        row = {"corpus": corpus}
        if path is not None:
            c = counts(path)
            row |= {"alpha_paper": alpha_paper(c), "alpha_matched": alpha_matched(c)}
        if p:
            j = p["conditions"]["num_ind"]["report"]["joint"]
            row |= {"layer": j["layer"], "beta": j["beta_direct"]["mean"], "beta_sd": j["beta_direct"]["std"],
                    "rho": j["rho"]["mean"], "ev": j["ev"]["mean"], "r2": j["r2_direct"]["mean"]}
        if f:
            s = f["conditions"]["fine"]["report"]["selected_layer"]
            row |= {"layer_fine": s["layer"], "beta_fine": s["beta_cont"]["mean"], "r2_fine": s["r2_cont"]["mean"]}
        rows.append(row)
    d = pd.DataFrame(rows)
    print(d.round(3).to_string(index=False))
    for b in ("beta", "beta_fine"):
        for a in ("alpha_paper", "alpha_matched"):
            v = d.dropna(subset=[a, b]) if {a, b} <= set(d) else d.iloc[:0]
            if len(v) >= 3:
                print(f"  {a:13s} vs {b:9s}: {corr(v[a], v[b])}")


def letters() -> None:
    print("== R4 controls: |rho| along PC1 at the joint layer (mean over 3 evaluation seeds)")
    rows = []
    for p in sorted((RES / "new/paper").glob("*/result.json")):
        d = load(p)
        if "let_fixedlen" not in d["conditions"] and "let_fixedlen" not in d.get("skipped_conditions", {}):
            continue
        row = {"model": d["model"].split("/")[-1]}
        for cond, v in d["conditions"].items():
            j = v["report"]["joint"]
            row[cond] = j["rho"]["mean"]
            row[f"{cond}_layer"] = j["layer"]
        row["skipped"] = ",".join(d.get("skipped_conditions", {}))
        rows.append(row)
    if rows:
        print(pd.DataFrame(rows).round(3).to_string(index=False))


def layer_selection() -> None:
    print("== layer selection: joint vs variance-only vs rho-only (num_ind, evaluation seeds)")
    rows = []
    for p in sorted((RES / "new/paper").glob("*/result.json")):
        d = load(p)
        if "num_ind" not in d["conditions"]:
            continue
        r = d["conditions"]["num_ind"]["report"]
        rows.append({"model": d["model"].split("/")[-1],
                     **{f"{k}_{m}": (r[k][m]["mean"] if isinstance(r[k][m], dict) else r[k][m])
                        for k in ("joint", "variance_only", "rho_only") for m in ("layer", "rho", "ev", "beta_direct")}})
    if rows:
        print(pd.DataFrame(rows).round(3).to_string(index=False))


# HF id -> model name in the paper's tables (rebuttal/cpu_analyses.py)
PAPER_NAMES = {
    "tiiuae/falcon-rw-1b": "Falcon-RW-1B", "tiiuae/falcon-rw-7b": "Falcon-RW-7B",
    "togethercomputer/RedPajama-INCITE-Base-3B-v1": "INCITE-3B", "togethercomputer/RedPajama-INCITE-7B-Base": "INCITE-7B",
    "openlm-research/open_llama_3b": "OpenLLaMA-3B", "openlm-research/open_llama_7b": "OpenLLaMA-7B",
    "openlm-research/open_llama_13b": "OpenLLaMA-13B", "allenai/OLMo-7B": "OLMo-7B-2T",
    "allenai/OLMo-7B-Twin-2T": "OLMo-7B-Twin-2T", "bigcode/starcoderbase-1b": "StarCoderBase-1B",
    "bigcode/starcoderbase-3b": "StarCoderBase-3B", "bigcode/starcoderbase-7b": "StarCoderBase-7B",
    "bigcode/starcoderbase": "StarCoderBase-15.5B", "LLM360/Amber": "LLM360/Amber", "LLM360/Crystal": "LLM360/Crystal",
    "allenai/Olmo-3-1125-32B": "OLMo-3-32B", "KnutJaegersberg/btlm-3b-8k-base": "BTLM-3B-8K",
    "llm-jp/llm-jp-3-1.8b": "LLM-JP-3-1.8B", "llm-jp/llm-jp-3-3.7b": "LLM-JP-3-3.7B",
    "llm-jp/llm-jp-3-7.2b": "LLM-JP-3-7.2B", "llm-jp/llm-jp-3-13b": "LLM-JP-3-13B", "LLM360/K2": "LLM360/K2",
}


def paper_fine() -> None:
    from rebuttal import cpu_analyses as C
    from rebuttal.jobs import K2, PAPER_MODELS

    print("== R5 10-group beta on the paper's models at the frozen layer L*")
    ref = C.load().set_index("model")
    rows = []
    for hf, rev, _, _, L in PAPER_MODELS + [K2]:
        slug = hf.replace("/", "_") + (f"@{rev}" if rev else "")
        sub = "k2" if hf == K2[0] else "paper"
        d = load(RES / f"{sub}/fine/{slug}/result.json")
        if not d:
            continue
        rep = d["conditions"]["fine"]["report"]
        fr = rep.get(f"layer_{L}") or rep["selected_layer"]
        name = PAPER_NAMES[hf]
        rows.append({"model": name, "dataset": ref.loc[name, "dataset"], "included": bool(ref.loc[name, "included"]),
                     # beta10: E06 continuous fit through all prompts, PC1 = a + s * B**log10(n)
                     # (the r2 of the 9-gap geometric fit is uninformative when gaps are near-equal)
                     "L": L, "beta3": ref.loc[name, C.BETA], "beta10": fr["beta_cont"]["mean"],
                     "beta10_sd": fr["beta_cont"]["std"], "r2_10": fr["r2_cont"]["mean"],
                     "gap_err": fr["err_fine"]["mean"], "beta_gaps": fr["beta_fine"]["mean"], "rho": fr["rho"]["mean"],
                     "alpha": ref.loc[name, "alpha"], "alpha_m": ref.loc[name, "alpha_m"]})
    d = pd.DataFrame(rows)
    print(d.drop(columns=["alpha", "alpha_m"]).round(3).to_string(index=False))
    print(f"  median R^2 (10 groups) {d.r2_10.median():.2f} (IQR {d.r2_10.quantile(.25):.2f}-{d.r2_10.quantile(.75):.2f});"
          f" median seed s.d. {d.beta10_sd.median():.3f}")
    print(f"  10-group vs 3-gap beta, all models: {corr(d.beta3, d.beta10)}")
    print(f"  9-gap geometric beta vs 3-gap beta: {corr(d.beta3, d.beta_gaps)}; median relative gap error {d.gap_err.median():.2f}")
    for label, m in (("6 retained corpora", d.included),
                     ("7 corpora (+ Stack)", d.included | (d.dataset == "Stack v1.2")),
                     ("all 10 corpora", d.dataset.notna())):
        t = d[m].groupby("dataset").agg(alpha=("alpha", "first"), alpha_m=("alpha_m", "first"), beta10=("beta10", "mean"))
        if len(t) >= 3:
            print(f"  {label:20s} paper alpha: {corr(t.alpha, t.beta10)}")
            print(f"  {label:20s} matched    : {corr(t.alpha_m, t.beta10)}")


def dd_beta(rev: str) -> pd.DataFrame | None:
    """E06 10-group beta (continuous fit, selected layer) of the 25 DataDecide models at one revision."""
    final = ROOT / ".tmp/dd_ref/beta_fine/step69369-seed-default/summary.csv"
    for p in (RES / f"dd_ckpt/datadecide/{rev}/summary.csv", RES / f"dd_seeds/datadecide/{rev}/summary.csv",
              final if rev == "step69369-seed-default" else Path("/nonexistent")):
        if p.exists():
            return pd.read_csv(p).set_index("recipe")
    return None


MIDDLE = range(6, 12)  # Exp. 2: alpha-beta clear at every layer 6-11 when all models share the layer


def dd_beta_fixed(rev: str) -> pd.DataFrame | None:
    """beta_cont at fixed layers from the per-seed, per-layer records: layer 8 and the mean of 6-11."""
    dirs = [RES / f"dd_ckpt/datadecide/{rev}", RES / f"dd_seeds/datadecide/{rev}",
            ROOT / f".tmp/dd_ref/beta_fine/{rev}"]
    d = next((x for x in dirs if (x / "summary.csv").exists()), None)
    if d is None:
        return None
    rows = {}
    for f in d.glob("*.json"):
        j = json.loads(f.read_text())
        per = [{int(l): v.get("beta_cont", np.nan) for l, v in s["layers"].items()} for s in j["per_seed"]]
        b = pd.DataFrame(per).mean()
        rows[j["recipe"]] = {"beta_L8": b[8], "beta_mid": b[list(MIDDLE)].mean()}
    return pd.DataFrame(rows).T


def dd_alpha() -> pd.DataFrame:
    return pd.read_csv(ROOT / ".tmp/dd_ref/E11_alpha_probed_numbers/per_model.csv").set_index("model")[
        ["alpha_old", "alpha_new", "family"]]


def dd_checkpoints() -> None:
    from rebuttal.jobs import DD_CKPT_STEPS

    print("== R1 DataDecide: beta during training (25 recipes; E06 protocol, continuous-fit beta)")
    a = dd_alpha()
    final = dd_beta("step69369-seed-default")
    rows = []
    for step in DD_CKPT_STEPS + [69369]:
        b = dd_beta(f"step{step}-seed-default")
        if b is None:
            continue
        d = a.join(b[["beta_cont", "r2_cont", "rho", "layer"]], how="inner")
        r_old, _ = pearsonr(d.alpha_old, d.beta_cont)
        r_new, p_new = pearsonr(d.alpha_new, d.beta_cont)
        s_new, _ = spearmanr(d.alpha_new, d.beta_cont)
        nd = d[d.family != "dolma"]
        r_nd, _ = pearsonr(nd.alpha_new, nd.beta_cont)
        stab = spearmanr(d.beta_cont, final.loc[d.index, "beta_cont"])[0] if final is not None else np.nan
        fx = a.join(dd_beta_fixed(f"step{step}-seed-default"), how="inner")
        r_l8 = pearsonr(fx.alpha_new, fx.beta_L8)[0]
        r_mid, p_mid = pearsonr(fx.alpha_new, fx.beta_mid)
        rows.append({"step": step, "tokens_B": round(step / 69369 * 100, 1),  # 100B tokens at the final step 69369
                     "n": len(d), "beta_mean": d.beta_cont.mean(), "beta_sd": d.beta_cont.std(),
                     "r2_median": d.r2_cont.median(), "rho_median": d.rho.median(),
                     "r_alpha_old": r_old, "r_alpha_matched": r_new, "p_matched": p_new, "rho_matched": s_new,
                     "r_matched_no_dolma": r_nd, "rank_vs_final": stab,
                     "r_matched_L8": r_l8, "r_matched_mid": r_mid, "p_mid": p_mid})
    if rows:
        print(pd.DataFrame(rows).round(3).to_string(index=False))


def dd_seeds() -> None:
    from rebuttal.jobs import DD_SEEDS

    print("== R2 DataDecide: training-seed noise of beta (final step; default seed + aux seeds)")
    a = dd_alpha()
    cols = {}
    for s in ["seed-default"] + DD_SEEDS:
        b = dd_beta(f"step69369-{s}")
        if b is not None:
            cols[s] = b.beta_cont
    if len(cols) < 2:
        return
    B = pd.DataFrame(cols).dropna()
    within = B.var(axis=1, ddof=1).mean()
    between = B.mean(axis=1).var(ddof=1)
    print(f"  recipes with all seeds: {len(B)}; per-recipe seed s.d. median {B.std(axis=1).median():.3f};"
          f" between-recipe s.d. {B.mean(axis=1).std():.3f}")
    icc = (between - within / B.shape[1]) / (between - within / B.shape[1] + within)
    print(f"  share of beta variance between recipes (ICC(1)) = {icc:.2f}")
    for s1 in B:
        for s2 in B:
            if s1 < s2:
                print(f"  {s1} vs {s2}: {corr(B[s1], B[s2])}")
    d = a.join(B.mean(axis=1).rename("beta"), how="inner")
    print(f"  alpha_old     vs seed-mean beta: {corr(d.alpha_old, d.beta)}")
    print(f"  alpha_matched vs seed-mean beta: {corr(d.alpha_new, d.beta)}")
    for s in B:
        dd = a.join(B[s].rename("beta"), how="inner")
        print(f"  alpha_matched vs beta ({s}): {corr(dd.alpha_new, dd.beta)}")
    for col in ("beta_L8", "beta_mid"):
        F = pd.DataFrame({s: dd_beta_fixed(f"step69369-{s}")[col] for s in B.columns}).dropna().astype(float)
        w, bt = F.var(axis=1, ddof=1).mean(), F.mean(axis=1).var(ddof=1)
        icc = (bt - w / F.shape[1]) / (bt - w / F.shape[1] + w)
        pair = [pearsonr(F[x], F[y])[0] for x in F for y in F if x < y]
        dd = a.join(F.mean(axis=1).rename("beta"), how="inner")
        print(f"  fixed {col}: seed s.d. {F.std(axis=1).median():.3f}, between s.d. {F.mean(axis=1).std():.3f},"
              f" ICC {icc:.2f}, seed-pair r {min(pair):.2f}-{max(pair):.2f};"
              f" matched alpha vs seed-mean beta: {corr(dd.alpha_new, dd.beta)}")


def comparison() -> None:
    """R6 (a1nj 'downstream', AI review 'behaviour'): number-comparison accuracy (appendix scoring,
    reproduced to 3 decimals) vs beta across the paper's models, with and without StarCoderBase, and
    partial on log parameters (accuracy grows with size)."""
    from rebuttal import cpu_analyses as C
    from rebuttal.jobs import K2, PAPER_MODELS

    print("== R6 number comparison vs beta (paper's models)")
    ref = C.load().set_index("model")
    rows = []
    for hf, rev, *_ in PAPER_MODELS + [K2]:
        slug = hf.replace("/", "_") + (f"@{rev}" if rev else "")
        f = next((p for p in (RES / f"{s}/comparison/{slug}.json" for s in ("paper", "k2", "new")) if p.exists()), None)
        if f is None:
            continue
        sh = load(f)["shots"]
        name = PAPER_NAMES[hf]
        rows.append({"model": name, "beta": ref.loc[name, C.BETA], "logp": ref.loc[name, "logp"],
                     **{f"acc{k}": sh[k]["accuracy"] for k in sorted(sh)}})
    d = pd.DataFrame(rows)
    if len(d) < 5:
        print(f"  only {len(d)} models so far")
        return
    print(d.round(3).to_string(index=False))
    for label, m in (("all", d.model.notna()), ("without StarCoderBase", ~d.model.str.startswith("StarCoderBase"))):
        for k in [c for c in d if c.startswith("acc")]:
            v = d[m].dropna(subset=[k])  # OLMo-3-32B was scored on 0- and 1-shot only
            rp, pp = C.partial_r(v.beta.values, v[k].values, v.logp.values)
            print(f"  {label:22s} {k}: {corr(v.beta, v[k])}  partial on log params r={rp:+.2f} (p={pp:.3f})")


def dd_comparison() -> None:
    print("== R6b number comparison vs beta on the 25 DataDecide 1B models (final step, default seed)")
    a = dd_alpha()
    b = dd_beta("step69369-seed-default")
    fx = dd_beta_fixed("step69369-seed-default")
    rows = []
    for f in sorted((RES / "dd_seeds/comparison").glob("allenai_DataDecide-*.json")):
        j = load(f)
        recipe = j["model"].removeprefix("allenai/DataDecide-").removesuffix("-1B")
        rows.append({"recipe": recipe, **{f"acc{k}": v["accuracy"] for k, v in j["shots"].items()}})
    d = pd.DataFrame(rows).set_index("recipe").join(b[["beta_cont"]]).join(fx[["beta_mid"]].astype(float)).join(a)
    print(f"  n = {len(d)}; accuracy range by shot: " +
          ", ".join(f"{k} {d[k].min():.2f}-{d[k].max():.2f}" for k in d if k.startswith("acc")))
    for k in [c for c in d if c.startswith("acc")]:
        print(f"  {k}: vs beta (selected) {corr(d.beta_cont, d[k])} | vs beta (layers 6-11) {corr(d.beta_mid, d[k])}")


SECTIONS = {"dd_comparison": dd_comparison, "fineweb": fineweb, "letters": letters, "layer": layer_selection, "paper": paper_fine,
            "dd_ckpt": dd_checkpoints, "dd_seeds": dd_seeds, "comparison": comparison}

if __name__ == "__main__":
    for name in sys.argv[1:] or SECTIONS:
        SECTIONS[name]()
        print()
