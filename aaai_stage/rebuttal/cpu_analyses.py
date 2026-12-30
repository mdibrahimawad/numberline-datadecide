"""CPU analyses quoted in the rebuttal (aaai/reviewers/*.tex), from the paper's own result tables.

    .venv/bin/python -m rebuttal.cpu_analyses

  1. matched alpha (E11 definition: slope of log median count vs log group centre over the four
     probed groups) on the paper's corpora: 6 retained and all 10, leave-one-out, exact permutation
  2. inclusion multiverse: 216 threshold rules, corpus-level alpha-beta correlation
  3. scale: beta vs log parameters, partial correlations, within-corpus size effect
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

DATA = "results_aaai/data"
# matched alpha per corpus, computed from the paper's count files with the E11 definition
MATCHED_ALPHA = {
    "LLM-JP Corpus v3": -1.384, "RedPajama-Data-1T": -1.369, "SlimPajama-627B": -1.347,
    "Falcon RefinedWeb": -1.335, "OLMo-3 complete training mixture": -1.291, "AmberDatasets": -1.265,
    "K2Datasets": -1.263, "CrystalCoderDatasets": -1.245, "Dolma v1.5 (OLMo-7B)": -1.202, "Stack v1.2": -1.085,
}
PARAMS_B = {
    "Falcon-RW-1B": 1.3, "Falcon-RW-7B": 7.5, "INCITE-3B": 2.8, "INCITE-7B": 6.9, "OLMo-7B-2T": 6.9,
    "OLMo-7B-Twin-2T": 6.9, "StarCoderBase-1B": 1.1, "StarCoderBase-3B": 3, "StarCoderBase-7B": 7,
    "StarCoderBase-15.5B": 15.5, "OpenLLaMA-3B": 3, "OpenLLaMA-7B": 7, "OpenLLaMA-13B": 13, "LLM360/Amber": 6.7,
    "LLM360/Crystal": 7, "LLM360/K2": 65, "OLMo-3-32B": 32, "BTLM-3B-8K": 2.6, "LLM-JP-3-1.8B": 1.8,
    "LLM-JP-3-3.7B": 3.7, "LLM-JP-3-7.2B": 7.2, "LLM-JP-3-13B": 13,
}
BETA = "beta_expo_mean"


def load() -> pd.DataFrame:
    est = pd.read_csv(f"{DATA}/alpha_beta_all_models_estimators.csv")
    sel = pd.read_csv(f"{DATA}/alpha_beta_model_selection.csv")
    d = sel.merge(est[["model", BETA]], on="model")
    d["alpha_m"] = d.dataset.map(MATCHED_ALPHA)
    d["logp"] = np.log10(d.model.map(PARAMS_B))
    return d


def corpus_table(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby("dataset").agg(alpha=("alpha", "first"), alpha_m=("alpha_m", "first"),
                                    beta=(BETA, "mean"), logp=("logp", "mean"))


def partial_r(x, y, z) -> tuple[float, float]:
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    r = stats.pearsonr(rx, ry)[0]
    n = len(x)
    return r, 2 * stats.t.sf(abs(r * np.sqrt((n - 3) / (1 - r * r))), n - 3)


def exact_perm_p(x, y, fn) -> float:
    obs = fn(x, y)[0]
    return float(np.mean([fn(x, p)[0] >= obs - 1e-12 for p in itertools.permutations(y)]))


def matched_alpha(d: pd.DataFrame) -> None:
    print("== 1. matched alpha on the paper's corpora")
    for label, sub in [("6 retained", d[d.included]), ("all 10", d)]:
        c = corpus_table(sub)
        for a in ["alpha", "alpha_m"]:
            r, pr = stats.pearsonr(c[a], c.beta)
            rho, prho = stats.spearmanr(c[a], c.beta)
            print(f"  {label:10s} {a:8s} r={r:.2f} (p={pr:.3f})  rho={rho:.2f} (p={prho:.3f})")
    c = corpus_table(d[d.included])
    for a in ["alpha", "alpha_m"]:
        loo = {k: (stats.pearsonr(c.drop(k)[a], c.drop(k).beta)[0], stats.spearmanr(c.drop(k)[a], c.drop(k).beta)[0])
               for k in c.index}
        print(f"  6 retained {a}: LOO r {min(v[0] for v in loo.values()):.2f}-{max(v[0] for v in loo.values()):.2f}, "
              f"without Dolma r={loo['Dolma v1.5 (OLMo-7B)'][0]:.2f}; exact one-sided permutation p: "
              f"r {exact_perm_p(c[a].values, c.beta.values, stats.pearsonr):.3f}, "
              f"rho {exact_perm_p(c[a].values, c.beta.values, stats.spearmanr):.3f}")
    c = corpus_table(d[d.dataset != "Stack v1.2"])
    print("  all 10 without Stack, alpha_m: r=%.2f (p=%.3f) rho=%.2f (p=%.3f)"
          % (*stats.pearsonr(c.alpha_m, c.beta), *stats.spearmanr(c.alpha_m, c.beta)))


def multiverse(d: pd.DataFrame) -> None:
    print("== 2. inclusion multiverse")
    rows = []
    for rho, ev, margin, r2, stage in itertools.product([.80, .85, .90], [.25, .30, .35], [.05, .10, .15],
                                                       [0, .1, .2, .3], [True, False]):
        keep = (d.numeric_min_rho >= rho) & (d.numeric_min_ev >= ev) & (d.rho_separation >= margin) & (d.median_r2_beta > r2)
        if stage:
            keep &= d.training_stage_pass
        c = corpus_table(d[keep])
        if len(c) >= 4:
            rows.append(dict(n=len(c), dolma="Dolma v1.5 (OLMo-7B)" in c.index, stack="Stack v1.2" in c.index,
                             r=stats.pearsonr(c.alpha, c.beta)[0], rho=stats.spearmanr(c.alpha, c.beta)[0],
                             r_m=stats.pearsonr(c.alpha_m, c.beta)[0], rho_m=stats.spearmanr(c.alpha_m, c.beta)[0]))
    v = pd.DataFrame(rows)
    print(f"  216 rules, {len(v)} keep >= 4 corpora ({v.n.min()}-{v.n.max()}); with Dolma {v["dolma"].sum()}, with Stack {v["stack"].sum()}")
    for col in ["r", "rho", "r_m", "rho_m"]:
        print(f"  {col:6s} >0 in {np.mean(v[col] > 0) * 100:.0f}%  median {v[col].median():.2f}  range [{v[col].min():.2f}, {v[col].max():.2f}]")


def scale(d: pd.DataFrame) -> None:
    print("== 3. scale")
    print("  beta vs log params, 22 models: r=%.2f (p=%.2f)" % stats.pearsonr(d.logp, d[BETA]))
    inc = d[d.included]
    print("  model level, 10 retained: r=%.2f, partial | log params r=%.2f (p=%.3f)"
          % (stats.pearsonr(inc.alpha, inc[BETA])[0], *partial_r(inc.alpha.values, inc[BETA].values, inc.logp.values)))
    c = corpus_table(inc)
    print("  corpus level, 6 retained: r=%.2f, partial | mean log params r=%.2f (p=%.3f)"
          % (stats.pearsonr(c.alpha, c.beta)[0], *partial_r(c.alpha.values, c.beta.values, c.logp.values)))
    g = d.groupby("dataset")[BETA]
    within = sum(((x - x.mean()) ** 2).sum() for _, x in g)
    print("  between-corpus share of beta variance: %.2f" % (1 - within / ((d[BETA] - d[BETA].mean()) ** 2).sum()))
    m = d[d.groupby("dataset").model.transform("count") > 1].copy()
    m["bc"] = m[BETA] - m.groupby("dataset")[BETA].transform("mean")
    m["lc"] = m.logp - m.groupby("dataset").logp.transform("mean")
    print("  within-corpus beta vs log size (n=%d): r=%.2f (p=%.2f)" % (len(m), *stats.pearsonr(m.lc, m.bc)))


def main() -> None:
    d = load()
    matched_alpha(d)
    multiverse(d)
    scale(d)


if __name__ == "__main__":
    main()
