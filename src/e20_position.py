"""Review W1: where do 3-digit numbers sit between the 2- and 4-digit bands, and is beta changed without them?
position = (mean PC1 of bands 4,5 - mean of band 1) / (band 8 - band 1), layers 5-11, median of prompt seeds 45-47.
A logarithmic line puts the 3-digit bands at 0.5; a thousands reading of `,482` pushes them towards 1.
Usage: python -m src.e20_position   (writes results/e20/w1_position.json)"""
import glob
import json
from pathlib import Path

import numpy as np

from src.beta_fine import fit_continuous

SEEDS, LAYERS = (45, 46, 47), range(5, 12)
NO3 = (1, 2, 7, 8)


def measures(npz):
    d = np.load(npz)
    pos, b_no3 = [], []
    for s in SEEDS:
        t, g, pc = d[f"seed{s}_targets"], d[f"seed{s}_groups"], d[f"seed{s}_pc_scores"]
        q = []
        for L in LAYERS:
            mu = np.array([pc[L, g == k, 0].mean() for k in (1, 2, 4, 5, 7, 8)])
            mu = mu if mu[-1] > mu[0] else -mu
            q.append(((mu[2] + mu[3]) / 2 - mu[0]) / (mu[5] - mu[0]))
        pos.append(np.mean(q))
        k = np.isin(g, NO3)
        b_no3.append(np.mean([fit_continuous(np.log10(t[k]) - 1, pc[L, k, 0].astype(float))[0] for L in LAYERS]))
    return {"position3": float(np.median(pos)), "beta_no3": float(np.median(b_no3))}


def main():
    out = {}
    for f in sorted(glob.glob("results/e18/b/*_s[0-9]*/eq_t*.npz")) + sorted(glob.glob("results/e20/b/*_s[0-9]/*_t*.npz")):
        p = Path(f)
        out[f"{p.parts[1]}/{p.parent.name}/{p.stem}"] = measures(p)
    for f in sorted(glob.glob("results/e18/a1/*.npz")):
        out[f"a1/{Path(f).stem}"] = measures(f)
    Path("results/e20/w1_position.json").write_text(json.dumps(out, indent=1))
    print(len(out), "files")


if __name__ == "__main__":
    # self-check: a perfectly logarithmic line puts the 3-digit bands at 0.5
    u = np.array([1 + g / 3 for g in (1, 2, 4, 5, 7, 8)])
    assert abs(((u[2] + u[3]) / 2 - u[0]) / (u[5] - u[0]) - 0.5) < 1e-9
    main()
