"""E18 P1 (exploratory, IDEAS.md): is compression a loss of information or only a bent line?

From the saved top-5 PCA scores (per layer, per prompt), 5-fold cross-validated linear read-out R² of
log10 n and of n (inside-length bands 1,2,4,5,7,8; mean over layers 5-11 scaled by depth; median over
prompt seeds). Run for every condition folder that has npz files (A1 standard, C eqnf/prose/arrow).

    python -m src.e18_p1_probe      # -> results/e18/p1_probe.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.e18_stage_a import INSIDE_GROUPS, OUT, PROMPT_SEEDS, layer_range


def cv_r2(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0) -> float:
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.zeros_like(y)
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        A = np.column_stack([np.ones(len(tr)), X[tr]])
        w = np.linalg.lstsq(A, y[tr], rcond=None)[0]
        pred[te] = np.column_stack([np.ones(len(te)), X[te]]) @ w
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def probe(npz: Path) -> dict:
    d = np.load(npz)
    n_layers = d[f"seed{PROMPT_SEEDS[0]}_pc_scores"].shape[0] - 1
    out = {"r2_log": [], "r2_lin": [], "r2_log_pc1": []}
    for s in PROMPT_SEEDS:
        g, t = d[f"seed{s}_groups"], d[f"seed{s}_targets"]
        k = np.isin(g, INSIDE_GROUPS)
        per = {key: [] for key in out}
        for layer in layer_range(n_layers):
            X = d[f"seed{s}_pc_scores"][layer, k].astype(float)
            per["r2_log"].append(cv_r2(X, np.log10(t[k])))
            per["r2_lin"].append(cv_r2(X, t[k] / 1000))
            per["r2_log_pc1"].append(cv_r2(X[:, :1], np.log10(t[k])))
        for key in out:
            out[key].append(float(np.mean(per[key])))
    return {key: float(np.median(v)) for key, v in out.items()}


def main() -> int:
    res = {}
    for folder in [OUT / "a1", *sorted((OUT / "c").glob("*"))]:
        for p in sorted(folder.glob("*.npz")):
            if ".tmp" in p.name or not p.stem.startswith("dolma1_7"):
                continue
            res.setdefault(folder.name, {})[p.stem] = probe(p)
    (OUT / "p1_probe.json").write_text(json.dumps(res, indent=1))
    for cond, rows in res.items():
        for rec in ("dolma1_7__", "dolma1_7-no-code__"):
            v = [r for n, r in rows.items() if n.startswith(rec) and any(s in n for s in ("300M", "750M", "1B"))]
            if v:
                print(f"{cond:6s} {rec:20s} n={len(v)} " + " ".join(
                    f"{k}={np.median([x[k] for x in v]):.3f}" for k in v[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
