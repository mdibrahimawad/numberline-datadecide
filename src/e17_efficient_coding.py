"""E17: efficient-coding prediction of β (training counts only) vs robust β (E16).
See experiments/E17_efficient_coding_robust_beta/PREREG.md.

    python -m src.e17_efficient_coding --out results/e17
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.beta_fine import band
from src.decade_metrics import load_counts
from src.e16_analysis import INSIDE_GROUPS, _demean, _family_and_code, _r, _resid, lofo
from src.efficient_coding import coded_beta

REPO = Path(__file__).resolve().parent.parent
QS = {"q1": 1.0, "q1/2": 0.5, "q1/3": 1 / 3}
TESTS = ("r_all", "r_within_family", "r_partial_code", "r_zero_code")


def stats_for(x, b, fam, code, zero):
    return {"r_all": _r(x, b), "r_within_family": _r(_demean(x, fam), _demean(b, fam)),
            "r_partial_code": _r(_resid(x, code), _resid(b, code)), "r_zero_code": _r(x[zero], b[zero])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/e17")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    target = json.loads((REPO / "results/e16/beta_target.json").read_text())
    counts = load_counts(REPO / "results/corpus_alpha_datadecide", seed=2)
    fam_map, code_map = _family_and_code()
    recipes = sorted(target)
    assert set(recipes) <= set(counts), "missing exact counts"
    ns = np.array(sorted({n for g in INSIDE_GROUPS for n in band(g) if n <= 10000}))
    beta = np.array([target[r]["beta"] for r in recipes])
    fam = np.array([fam_map.get(r, r) for r in recipes])
    code = np.array([code_map[r] for r in recipes])
    zero = code == 0
    pred = {k: np.array([coded_beta(counts[r], q, ns) for r in recipes]) for k, q in QS.items()}
    X = {k: np.log10(v) for k, v in pred.items()}

    observed = {}
    for k, x in X.items():
        row = stats_for(x, beta, fam, code, zero)
        row["spearman_all"] = float(spearmanr(x, beta)[0])
        row["spearman_zero_code"] = float(spearmanr(x[zero], beta[zero])[0])
        row.update(lofo(x, beta, fam))
        row["pred_median"] = float(np.median(pred[k]))
        observed[k] = row

    rng = np.random.default_rng(17)
    zi = np.flatnonzero(zero)
    null = {t: np.empty(1000) for t in TESTS}
    for i in range(1000):
        b = beta[rng.permutation(25)]
        bz = beta.copy()
        bz[zi] = beta[zi][rng.permutation(len(zi))]
        best = {t: 0.0 for t in TESTS}
        for x in X.values():
            s = stats_for(x, b, fam, code, zero)
            s["r_zero_code"] = _r(x[zero], bz[zero])
            for t in TESTS:
                best[t] = max(best[t], abs(s[t]))
        for t in TESTS:
            null[t][i] = best[t]
    familywise = {}
    for t in TESTS:
        ob = max(abs(observed[k][t]) for k in X)
        familywise[t] = {"observed_best_abs_r": ob, "null_q95": float(np.quantile(null[t], 0.95)),
                         "p_familywise": float((1 + (null[t] >= ob).sum()) / 1001)}

    x0, b0 = X["q1"][zero], beta[zero]
    r0 = _r(x0, b0)
    perm = np.array([_r(x0, b0[rng.permutation(len(b0))]) for _ in range(10000)])
    primary = {"r": r0, "p_one_sided": float((1 + (perm >= r0).sum()) / 10001), "n": int(zero.sum())}

    res = {"primary_q1_zero_code": primary, "familywise": familywise, "observed": observed,
           "per_recipe": {r: {"beta": float(beta[i]), "code_share": float(code[i]), "family": fam[i],
                              **{k: float(pred[k][i]) for k in pred}} for i, r in enumerate(recipes)}}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"primary": primary, "familywise": familywise,
                      "observed": observed}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
