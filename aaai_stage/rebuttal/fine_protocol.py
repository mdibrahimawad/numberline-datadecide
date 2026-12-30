"""E06 fine-beta definitions, copied unchanged from the DataDecide repository
(github.com/mdibrahimawad/numberline-datadecide, src/beta_fine.py and
src/datadecide_sweep.select_joint_layer at commit 99e3921) so that the 10-group beta
measured here on new models is definitionally identical to the DataDecide numbers.

Groups sit every third of a decade, centres 10**(1 + g/3), g = 0..9, each a +-10 % band;
prompts are `c1=c1,c2=c2,c3=c3,n=` with context numbers in [0, 10000].
"""

from __future__ import annotations

import math
import random

import numpy as np

from src.spacing_fit import fit_spacing_direct

N_GROUPS = 10
CENTRES = [10 ** (1 + g / 3) for g in range(N_GROUPS)]
COARSE = (0, 3, 6, 9)  # 10, 100, 1000, 10000
BAND = 0.10
UPPER = 10_000
N_PCS = 5


def band(g: int, rel: float = BAND) -> range:
    c = CENTRES[g]
    return range(math.ceil(c * (1 - rel)), math.floor(c * (1 + rel)) + 1)


def make_prompt(g: int, rng: random.Random, num_examples: int = 3) -> tuple[str, int]:
    n = rng.choice(band(g))
    ctx = [rng.randint(0, UPPER) for _ in range(num_examples)]
    return ",".join(f"{c}={c}" for c in ctx) + f",{n}=", n


def fit_geometric(gaps: np.ndarray) -> tuple[float, float, float]:
    """(b, R^2, relative error) of d_j = s * b**j on the raw gaps; the relative error
    (RMS residual / mean gap) is the fit quality that works for every b."""
    gaps = np.abs(np.asarray(gaps, dtype=float))
    b, scale, r2 = fit_spacing_direct(gaps)
    fitted = scale * b ** np.arange(len(gaps))
    err = float(np.sqrt(np.mean((gaps - fitted) ** 2)) / gaps.mean()) if gaps.mean() > 0 else float("nan")
    return b, r2, err


def fit_continuous(u: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(B, R^2) of y = a + s * B**u (u = log10 n) over all prompts; B = 1 is a log code."""
    from scipy.optimize import minimize_scalar

    u = np.asarray(u, float)
    y = np.asarray(y, float)
    if not np.all(np.isfinite(y)) or float(np.ptp(y)) == 0.0:
        return float("nan"), float("nan")

    def design(lb):
        z = np.exp(lb * u) if abs(lb) > 1e-6 else u
        return np.column_stack([np.ones_like(u), z])

    def sse(lb):
        X = design(lb)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef
        return float(r @ r)

    res = minimize_scalar(sse, bounds=(-6, 6), method="bounded")
    sst = float(((y - y.mean()) ** 2).sum())
    return float(np.exp(res.x)), (1 - res.fun / sst) if sst > 0 else float("nan")


def layer_metrics(states: np.ndarray, targets: np.ndarray, groups: np.ndarray):
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA

    if float(np.ptp(states.astype(np.float32), axis=0).max()) == 0.0:
        nan = float("nan")
        return ({"ev": nan, "rho": nan, "group_means": {}},
                np.zeros((states.shape[0], N_PCS), np.float16), np.zeros(N_PCS, np.float32))
    pca = PCA(n_components=min(N_PCS, states.shape[0], states.shape[1]))
    scores = pca.fit_transform(states.astype(np.float32))
    pc1 = scores[:, 0]
    u = np.log10(targets)
    if np.corrcoef(u, pc1)[0, 1] < 0:
        pc1 = -pc1
        scores[:, 0] = pc1
    rho = abs(float(spearmanr(targets, pc1)[0]))
    present = [g for g in range(N_GROUPS) if np.any(groups == g)]
    means = {g: float(pc1[groups == g].mean()) for g in present}
    out = {"ev": float(pca.explained_variance_ratio_[0]), "rho": rho,
           "group_means": {str(g): means[g] for g in present}}
    if len(present) == N_GROUPS:
        b, r2, err = fit_geometric(np.diff([means[g] for g in range(N_GROUPS)]))
        out.update(beta_fine=b ** 3, r2_fine=r2, err_fine=err)
    if all(g in means for g in COARSE):
        b, r2, err = fit_geometric(np.diff([means[g] for g in COARSE]))
        out.update(beta_coarse=b, r2_coarse=r2, err_coarse=err)
    out["beta_cont"], out["r2_cont"] = fit_continuous(u - 1, pc1)
    return out, scores.astype(np.float16), pca.explained_variance_ratio_.astype(np.float32)


def select_joint_layer(per_seed: list[dict[int, tuple[float, float]]]) -> dict:
    """argmax_layer median_seed sqrt(EV * |rho|), finite layers only; per_seed maps
    layer -> (ev, rho)."""
    layers = set.intersection(*(set(run) for run in per_seed))
    scores: dict[int, dict] = {}
    for layer in sorted(layers):
        q = [float(np.sqrt(run[layer][0] * abs(run[layer][1]))) if run[layer][0] >= 0 else float("nan")
             for run in per_seed]
        if np.all(np.isfinite(q)):
            scores[layer] = {"q_per_seed": q, "q_median": float(np.median(q))}
    if not scores:
        raise RuntimeError("no layer has finite EV and rho on every selection seed")
    best = max(scores, key=lambda layer: scores[layer]["q_median"])
    return {"selected_layer": int(best), "selected_q_median": scores[best]["q_median"],
            "layer_scores": {str(layer): v for layer, v in scores.items()}}
