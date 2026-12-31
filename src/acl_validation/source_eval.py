"""Joined-prompt readout for matched 300M continuations.

Keep the initial prompts (including misses) and the successful replacement
prompts. This allows fresh ten-band PCA both on identical inputs and after
the historical correct-first-integer filter. The all-arm intersection is
post-treatment selection and must only be used as a sensitivity check.
"""
from pathlib import Path
import random

import numpy as np
from scipy.linalg import eigh

from src import beta_fine as fine
from src.acl_validation.geometry import G, SEEDS, fit, middle, position

K = 100
LAYERS = tuple(middle(16))
ARMS = ("00", "10", "01", "11")


def _draw(generate, k=K, limit=100):
    """Reuse E18 draw order and independent RNGs, batching across prompt seeds."""
    rng = {seed: random.Random(seed) for seed in SEEDS}
    slots = [(s, g) for s in SEEDS for g in range(10) for _ in range(k)]
    pending = list(range(len(slots)))
    rows = []
    for attempt in range(limit):
        candidates = [fine.make_prompt(slots[i][1], rng[slots[i][0]]) for i in pending]
        outputs = generate([p for p, n in candidates])
        retry = []
        for i, (prompt, n), (got, text) in zip(pending, candidates, outputs, strict=True):
            rows.append((*slots[i], i, attempt, prompt, n, text, got == n))
            if got != n:
                retry.append(i)
        if not retry:
            break
        pending = retry
    keys = ("seed", "group", "slot", "attempt", "prompt", "target", "text", "ok")
    return dict(zip(keys, map(np.asarray, zip(*rows))))


def evaluate(model, tokenizer, outpath):
    """Write raw E18-precision hidden states, all candidate prompts and generations."""
    import torch

    param = next(model.parameters())
    if param.dtype != torch.float32 or not param.is_cuda:
        raise ValueError("Expected FP32 model on CUDA for evaluation")
    model.eval()
    with torch.autocast("cuda", enabled=False):
        rows = _draw(lambda prompts: fine.generate_first_integers(
            model, tokenizer, param.device, prompts, max_new=8, batch=64))
        kept = (rows["attempt"] == 0) | rows["ok"]
        states = fine.last_token_states(model, tokenizer, param.device,
                                        rows["prompt"][kept].tolist(), batch=64)
    if len(states) != 17 or not np.isfinite(states[list(LAYERS)]).all():
        raise ValueError("Invalid DataDecide states")
    out = Path(outpath)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **rows, layers=LAYERS, states=states[list(LAYERS)])
    tmp.replace(out)


def _pc1(states):
    """Deterministic centered PCA via the Gram matrix, no random SVD."""
    h = states.astype(np.float64)
    h -= h.mean(axis=0)
    matrix = h @ h.T if h.shape[0] <= h.shape[1] else h.T @ h
    last = len(matrix)-1
    values, vectors = eigh(matrix, subset_by_index=(last, last))
    if values[0] <= 0:
        return None, None
    scores = vectors[:, 0]*np.sqrt(values[0]) if h.shape[0] <= h.shape[1] else h @ vectors[:, 0]
    return scores, float(values[0]/np.trace(matrix))


def _readout(states, seed, group, target, keep):
    counts, fits = [], []
    for s in SEEDS:
        sel = keep & (seed == s)
        g = group[sel]
        counts.append(np.bincount(g, minlength=10).tolist())
        if min(counts[-1]) == 0:
            continue
        x = np.log10(target[sel].astype(float))-1
        use = np.isin(g, G)
        for layer, h in zip(LAYERS, states, strict=True):
            y, variance = _pc1(h[sel])
            if y is None:
                continue
            if (x-x.mean()) @ y < 0:
                y = -y
            row = fit(x[use], y[use])
            means = np.array([y[g == i].mean() for i in G])
            p3 = position(means)
            if row["converged"] and np.isfinite([row["beta"], p3]).all():
                fits.append(dict(seed=s, layer=layer, beta=float(row["beta"]), p3=float(p3),
                                 variance=variance, r2=float(row["r2"]), span=float(means[-1]-means[0]),
                                 bound=bool(row["bound_distance"] < .01)))
    result = dict(counts=counts, fits=fits, bounds=sum(r["bound"] for r in fits),
                  beta=None, p3=None)
    if len(fits) == len(SEEDS)*len(LAYERS):
        for key in ("beta", "p3"):
            per_seed = np.array([r[key] for r in fits]).reshape(len(SEEDS), -1).mean(1)
            result[key] = float(np.median(per_seed))
    return result


def summarize(paths):
    """Joint summary. Never impute a missing band, prompt seed or layer."""
    if set(paths) != set(ARMS):
        raise ValueError("Need all four arms")
    panels = {}
    n = len(SEEDS)*10*K
    common = np.ones(n, dtype=bool)
    for arm in ARMS:
        with np.load(paths[arm], allow_pickle=False) as data:
            if tuple(data["layers"]) != LAYERS:
                raise ValueError("Layer mismatch")
            d = {name: data[name] for name in data.files if name not in ("states", "layers")}
        first = d["attempt"] == 0
        if not (first[:n].all() and first.sum() == n and np.array_equal(d["slot"][:n], np.arange(n))):
            raise ValueError("Unexpected initial panel")
        for key in ("seed", "group", "prompt", "target"):
            if panels and not np.array_equal(d[key][:n], panels["00"][key][:n]):
                raise ValueError("Unmatched initial prompts")
        panels[arm] = d
        common &= d["ok"][:n]

    summary = {}
    for arm, d in panels.items():
        first = d["attempt"] == 0
        ok = d["ok"]
        keep = first | ok
        with np.load(paths[arm], allow_pickle=False) as data:
            states = data["states"]
        if states.shape[:2] != (len(LAYERS), keep.sum()) or not np.isfinite(states).all():
            raise ValueError("Invalid state archive")
        summary[arm] = {"copy": dict(initial_rate=float(ok[:n].mean()), tried=len(ok),
            accepted=int(ok.sum()), failed_slots=int(n-ok.sum()),
            by_group=[float(ok[first & (d["group"] == i)].mean()) for i in range(10)])}
        for mode, mask in (("unfiltered", first[keep]), ("filtered", ok[keep]),
                           ("common", np.pad(common, (0, int(keep.sum())-n)))):
            summary[arm][mode] = _readout(states, d["seed"][keep], d["group"][keep],
                                          d["target"][keep], mask)
    return summary
