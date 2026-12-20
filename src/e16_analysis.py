"""E16 analysis: metrics from the co-occurrence counts, robust beta target, tests + null.
Definitions: experiments/E16_number_cooccurrence/PREREG.md.

    python -m src.e16_analysis target  --out results/e16      # beta target only (no corpus data)
    python -m src.e16_analysis metrics --out results/e16      # metrics only (no beta)
    python -m src.e16_analysis tests   --out results/e16      # correlations, LOFO, null
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.beta_fine import fit_continuous
from src.e16_cooccurrence import (CONTEXTS, DELTA_STEP, FINE_PER_DECADE, N_FINE, SCOPES,
                                  ZERO_BIN, coarse_from_fine, from_npz)

REPO = Path(__file__).resolve().parent.parent
BETA_DIR = REPO / "results" / "beta_fine" / "step69369-seed-default"
INSIDE_GROUPS = (1, 2, 4, 5, 7, 8)
LAYERS = range(5, 12)           # hidden-state index (0 = embeddings), i.e. blocks 5..11
SEEDS = (45, 46, 47)
N_COARSE = 13                   # k = 0..12, centre 10^(k/3)
PMI_FIT_BINS = tuple(g + 3 for g in INSIDE_GROUPS)  # beta group g <-> coarse bin k = g + 3
MIN_PAIRS = 1000
CTX7 = ("comparison", "arithmetic", "range", "index", "date_year", "money_unit", "plain")
METRICS = ("closeness", "same_cross", "pmi_beta", "pmi_beta_noyear") + tuple(f"share_{c}" for c in CTX7)
CONFIRM_SCOPES = ("all", "text")
TESTS = ("r_all", "r_within_family", "r_partial_code", "r_zero_code")
N_PERM = 1000


# --------------------------------------------------------------------------- target

def robust_beta(npz_path: Path) -> dict:
    d = np.load(npz_path)
    per_seed = []
    for s in SEEDS:
        targets, groups = d[f"seed{s}_targets"], d[f"seed{s}_groups"]
        keep = np.isin(groups, INSIDE_GROUPS)
        u = np.log10(targets[keep]) - 1
        bs = [fit_continuous(u, d[f"seed{s}_pc_scores"][layer, keep, 0].astype(np.float64))[0]
              for layer in LAYERS]
        per_seed.append(float(np.mean(bs)))
    return {"beta": float(np.median(per_seed)), **{f"beta_seed{s}": b for s, b in zip(SEEDS, per_seed)}}


# --------------------------------------------------------------------------- metrics

def scope_acc(acc: dict, scope: str) -> dict:
    if scope in SCOPES:
        return acc[scope]
    return {k: acc["code"][k] + acc["text"][k] for k in acc["code"]}


def closeness(delta: np.ndarray) -> float:
    n = delta.sum()
    if n < MIN_PAIRS:
        return float("nan")
    c = np.cumsum(delta)
    return float(np.searchsorted(c, n / 2.0) * DELTA_STEP)


def same_cross(pairs: np.ndarray) -> float:
    p = pairs[:N_FINE, :N_FINE]  # numbers >= 1 only
    if p.sum() < 2 * MIN_PAIRS:
        return float("nan")
    dec = np.minimum(np.arange(N_FINE) // FINE_PER_DECADE, 4)
    same = dec[:, None] == dec[None, :]
    return float(p[same].sum() / p[~same].sum())


def coarse_pairs(pairs: np.ndarray) -> np.ndarray:
    m2k = np.array([coarse_from_fine(m) for m in range(N_FINE)])
    c = np.zeros((N_COARSE, N_COARSE))
    np.add.at(c, (m2k[:, None], m2k[None, :]), pairs[:N_FINE, :N_FINE])
    return c


def pmi_line(pairs: np.ndarray) -> np.ndarray | None:
    """Top eigenvector of the double-centred PMI of 1/3-decade bins, oriented to rise."""
    c = coarse_pairs(pairs)
    if c.sum() < 2 * MIN_PAIRS:
        return None
    p = (c + 0.5) / (c + 0.5).sum()
    pk = p.sum(1)
    pmi = np.log(p) - np.log(pk)[:, None] - np.log(pk)[None, :]
    j = np.eye(N_COARSE) - 1.0 / N_COARSE
    w, v = np.linalg.eigh(j @ pmi @ j)
    vec = v[:, np.argmax(w)]
    if np.corrcoef(np.arange(N_COARSE), vec)[0, 1] < 0:
        vec = -vec
    return vec


def pmi_beta(pairs: np.ndarray) -> float:
    vec = pmi_line(pairs)
    if vec is None:
        return float("nan")
    k = np.array(PMI_FIT_BINS, float)
    return fit_continuous(k / 3.0 - 1.0, vec[list(PMI_FIT_BINS)])[0]


def context_shares(ctx: np.ndarray) -> dict:
    per = ctx.sum(1).astype(float)
    tot = per.sum()
    named = dict(zip(CONTEXTS, per))
    named["date_year"] = named.pop("date") + named.pop("year")
    if tot < MIN_PAIRS:
        return {f"share_{c}": float("nan") for c in CTX7}
    return {f"share_{c}": named[c] / tot for c in CTX7}


def recipe_metrics(acc: dict) -> dict:
    out = {}
    for scope in ("all", "text", "code"):
        a = scope_acc(acc, scope)
        row = {"closeness": closeness(a["delta"]), "same_cross": same_cross(a["pairs"]),
               # PMI betas enter every test as log10 (a fit at its bound, e^6 = 403, would dominate r)
               "pmi_beta": float(np.log10(pmi_beta(a["pairs"]))),
               "pmi_beta_noyear": float(np.log10(pmi_beta(a["pairs_noyear"]))),
               **context_shares(a["context"]),
               "n_numbers": int(a["numbers"].sum()), "n_pairs": int(a["pairs"].sum() // 2),
               "tokens": int(a["tokens"])}
        out.update({f"{scope}:{k}": v for k, v in row.items()})
    return out


# --------------------------------------------------------------------------- tests

def _r(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _resid(y, z):
    X = np.column_stack([np.ones_like(z), z])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def _demean(y, fam):
    out = y.astype(float).copy()
    for f in np.unique(fam):
        out[fam == f] -= y[fam == f].mean()
    return out


def test_stats(x, beta, fam, code, zero) -> dict:
    ok = np.isfinite(x)
    if ok.sum() < len(x):  # code-only metric: defined on code recipes only
        return {t: float("nan") for t in TESTS}
    return {"r_all": _r(x, beta),
            "r_within_family": _r(_demean(x, fam), _demean(beta, fam)),
            "r_partial_code": _r(_resid(x, code), _resid(beta, code)),
            "r_zero_code": _r(x[zero], beta[zero])}


def lofo(x, beta, fam) -> dict:
    pred, base = np.empty_like(beta), np.empty_like(beta)
    for f in np.unique(fam):
        tr, te = fam != f, fam == f
        X = np.column_stack([np.ones(tr.sum()), x[tr]])
        coef = np.linalg.lstsq(X, beta[tr], rcond=None)[0]
        pred[te] = coef[0] + coef[1] * x[te]
        base[te] = beta[tr].mean()
    rmse = float(np.sqrt(np.mean((pred - beta) ** 2)))
    rmse0 = float(np.sqrt(np.mean((base - beta) ** 2)))
    return {"lofo_rmse": rmse, "lofo_rmse_mean_only": rmse0, "lofo_ratio": rmse / rmse0}


def run_tests(table: dict, seed: int = 16) -> dict:
    """table: recipe -> {beta, family, code_share, <scope>:<metric> ...}."""
    recipes = sorted(table)
    beta = np.array([table[r]["beta"] for r in recipes])
    fam = np.array([table[r]["family"] for r in recipes])
    code = np.array([table[r]["code_share"] for r in recipes])
    zero = code == 0
    keys = [f"{s}:{m}" for s in ("all", "text", "code") for m in METRICS]
    confirm = [f"{s}:{m}" for s in CONFIRM_SCOPES for m in METRICS]
    X = {k: np.array([table[r][k] for r in recipes], float) for k in keys}

    observed = {}
    for k in keys:
        x = X[k]
        row = test_stats(x, beta, fam, code, zero)
        ok = np.isfinite(x)
        if ok.sum() >= 4:
            from scipy.stats import spearmanr
            row["spearman_all" if ok.all() else "spearman_code_recipes"] = float(spearmanr(x[ok], beta[ok])[0])
        if np.isfinite(x).all():
            row.update(lofo(x, beta, fam))
        else:  # code-only metrics: descriptive r over the code recipes only
            ok = np.isfinite(x)
            row["r_code_recipes"] = _r(x[ok], beta[ok])
            row["n_code_recipes"] = int(ok.sum())
        observed[k] = row

    rng = np.random.default_rng(seed)
    zi = np.flatnonzero(zero)
    null = {t: np.empty(N_PERM) for t in (*TESTS, "any")}
    for i in range(N_PERM):
        b = beta[rng.permutation(len(beta))]
        bz = beta.copy()
        bz[zi] = beta[zi][rng.permutation(len(zi))]  # zero-code test: shuffle within the 18
        best = {t: 0.0 for t in TESTS}
        for k in confirm:
            s = test_stats(X[k], b, fam, code, zero)
            s["r_zero_code"] = _r(X[k][zero], bz[zero])
            for t in TESTS:
                if np.isfinite(s[t]):
                    best[t] = max(best[t], abs(s[t]))
        for t in TESTS:
            null[t][i] = best[t]
        null["any"][i] = max(best.values())

    summary = {}
    obs_best = {t: max(abs(observed[k][t]) for k in confirm if np.isfinite(observed[k][t])) for t in TESTS}
    obs_best["any"] = max(obs_best.values())
    for t in (*TESTS, "any"):
        summary[t] = {"observed_best_abs_r": obs_best[t],
                      "null_q95": float(np.quantile(null[t], 0.95)),
                      "p_familywise": float((1 + (null[t] >= obs_best[t]).sum()) / (N_PERM + 1))}

    # two co-primary tests: all:pmi_beta and all:pmi_beta_noyear (log10) in the zero-code
    # recipes, one-sided (r > 0), own permutation null; each at alpha = 0.025 (Bonferroni)
    primary = {}
    for key in ("all:pmi_beta", "all:pmi_beta_noyear"):
        x0, b0 = X[key][zero], beta[zero]
        r0 = _r(x0, b0)
        perm = np.array([_r(x0, b0[rng.permutation(len(b0))]) for _ in range(10000)])
        p1 = float((1 + (perm >= r0).sum()) / (len(perm) + 1))
        primary[key] = {"r": r0, "p_one_sided": p1, "n": int(zero.sum()), "passes_0.025": p1 < 0.025}
    return {"recipes": recipes, "observed": observed, "familywise": summary, "primary": primary}


# --------------------------------------------------------------------------- CLI

def _family_and_code() -> tuple[dict, dict]:
    from src.confounder_analysis import source_shares
    from src.decade_metrics import FAMILY

    shares = source_shares(REPO / "results" / "corpus_alpha_datadecide")
    return FAMILY, {r: v["code_share"] for r, v in shares.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("target", "metrics", "tests"))
    ap.add_argument("--out", default="results/e16")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.step == "target":
        t = {p.stem: robust_beta(p) for p in sorted(BETA_DIR.glob("*.npz"))}
        (out / "beta_target.json").write_text(json.dumps(t, indent=1))
        print(f"{len(t)} recipes -> {out / 'beta_target.json'}")
    elif a.step == "metrics":
        m = {p.stem: recipe_metrics(from_npz(np.load(p))) for p in sorted((out / "counts").glob("*.npz"))}
        (out / "metrics.json").write_text(json.dumps(m, indent=1))
        print(f"{len(m)} recipes -> {out / 'metrics.json'}")
    else:
        fam, code = _family_and_code()
        target = json.loads((out / "beta_target.json").read_text())
        metrics = json.loads((out / "metrics.json").read_text())
        assert set(target) == set(metrics), "beta and metrics must cover the same 25 recipes"
        table = {r: {"beta": target[r]["beta"], "family": fam.get(r, r), "code_share": code[r], **metrics[r]}
                 for r in target}
        res = run_tests(table)
        (out / "tests.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({"primary": res["primary"], "familywise": res["familywise"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
