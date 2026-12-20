"""E18 Stage A, parts A3 and A4. See experiments/E18_code_causes/PREREG_A3_A4.md.

A3 (context): the hidden state at a number's last token when the number sits in a short code line
    ("x = 345") vs a short sentence ("There were 345"); robust β per context and model.
A4 (behaviour): few-shot "Which is larger, a or b?"; correct when log P(correct) > log P(wrong).

    python -m src.e18_context_behaviour run    --models a34      # 1B dolma1_7 / no-code x 3 seeds
    python -m src.e18_context_behaviour run    --models all25    # A4 only, 25 recipes, seed default
    python -m src.e18_context_behaviour report
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from src.beta_fine import _by_length, _encode, band, fit_continuous, last_token_states

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "e18"
PROMPT_SEEDS = (45, 46, 47)
N_GROUPS = 10
INSIDE_GROUPS = (1, 2, 4, 5, 7, 8)
PER_GROUP = 100
LAYERS = range(5, 12)  # all A3/A4 models are 1B (16 layers)
CODE_TEMPLATES = ("x = {n}", "SIZE = {n}", "    return {n}", "value: {n}")
TEXT_TEMPLATES = ("There were {n}", "In total we counted {n}", "The box held {n}", "They found {n}")
RATIOS = (1.05, 1.15)
PAIRS_PER_CELL = 50
SHOTS = "Q: Which is larger, 7 or 4?\nA: 7\nQ: Which is larger, 31 or 58?\nA: 58\nQ: Which is larger, 205 or 190?\nA: 205\n"


def a34_models() -> list[dict]:
    out = []
    for rec in ("dolma1_7", "dolma1_7-no-code"):
        for ts in ("default", "large-aux-2", "large-aux-3"):
            out.append({"name": f"{rec}__1B__{ts}", "repo": f"allenai/DataDecide-{rec}-1B", "recipe": rec,
                        "train_seed": ts, "revision": f"step69369-seed-{ts}"})
    return out


def all25_models() -> list[dict]:
    recipes = sorted(p.stem for p in (REPO / "results/beta_fine/step69369-seed-default").glob("*.npz"))
    return [{"name": f"{r}__1B__default", "repo": f"allenai/DataDecide-{r}-1B", "recipe": r,
             "train_seed": "default", "revision": "step69369-seed-default"} for r in recipes]


# ----------------------------------------------------------------------------- A3

def numbers(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    vals, groups = [], []
    for g in range(N_GROUPS):
        pool = list(band(g))
        vals += [rng.choice(pool) for _ in range(PER_GROUP)]
        groups += [g] * PER_GROUP
    return np.array(vals), np.array(groups)


def context_beta(states_by_template: list[np.ndarray], targets: np.ndarray, groups: np.ndarray) -> float:
    """Average the templates' states, then per layer: PCA PC1 (oriented to rise with n), fit on the
    inside-length bands; mean over LAYERS."""
    from sklearn.decomposition import PCA

    mean = np.mean([s.astype(np.float32) for s in states_by_template], axis=0)
    keep = np.isin(groups, INSIDE_GROUPS)
    u = np.log10(targets)
    bs = []
    for layer in LAYERS:
        pc1 = PCA(n_components=1).fit_transform(mean[layer])[:, 0]
        if np.corrcoef(u, pc1)[0, 1] < 0:
            pc1 = -pc1
        bs.append(fit_continuous(u[keep] - 1, pc1[keep])[0])
    return float(np.mean(bs))


def run_a3(model, tok, dev, batch: int) -> dict:
    res = {}
    for ctx, templates in (("code", CODE_TEMPLATES), ("text", TEXT_TEMPLATES)):
        per_seed = []
        for s in PROMPT_SEEDS:
            vals, groups = numbers(s)
            states = [last_token_states(model, tok, dev, [t.format(n=int(v)) for v in vals], batch)
                      for t in templates]
            per_seed.append(context_beta(states, vals.astype(float), groups))
        res[ctx] = {"beta": float(np.median(per_seed)), "per_prompt_seed": per_seed}
    return res


# ----------------------------------------------------------------------------- A4

def pairs(seed: int) -> list[dict]:
    rng = random.Random(1000 + seed)
    out = []
    for g in INSIDE_GROUPS:
        pool = list(band(g))
        for r in RATIOS:
            made = 0
            while made < PAIRS_PER_CELL:
                a = rng.choice(pool)
                b = int(round(a * r))
                if len(str(a)) != len(str(b)) or a == b:
                    continue
                big, small = max(a, b), min(a, b)
                first, second = (big, small) if rng.random() < 0.5 else (small, big)
                out.append({"group": g, "ratio": r, "digits": len(str(big)), "a": first, "b": second,
                            "correct": big, "wrong": small})
                made += 1
    return out


def continuation_logprobs(model, tok, dev, prefixes: list[str], conts: list[str], batch: int) -> np.ndarray:
    import torch

    pre = _encode(tok, prefixes)
    cont = [tok(c, add_special_tokens=False)["input_ids"] for c in conts]
    full = [p + c for p, c in zip(pre, cont)]
    out = np.zeros(len(full))
    with torch.no_grad():
        for idx in _by_length(full, batch):
            x = torch.tensor([full[i] for i in idx], device=dev)
            logp = torch.log_softmax(model(input_ids=x, attention_mask=torch.ones_like(x),
                                           use_cache=False).logits.float(), -1)
            for row, i in enumerate(idx):
                n_c, n_p = len(cont[i]), len(pre[i])
                tgt = x[row, n_p:n_p + n_c]
                out[i] = float(logp[row, n_p - 1:n_p - 1 + n_c].gather(-1, tgt[:, None]).sum())
    return out


def run_a4(model, tok, dev, batch: int) -> dict:
    rows = []
    for s in PROMPT_SEEDS:
        ps = pairs(s)
        prefix = [f"{SHOTS}Q: Which is larger, {p['a']} or {p['b']}?\nA:" for p in ps]
        lc = continuation_logprobs(model, tok, dev, prefix, [f" {p['correct']}" for p in ps], batch)
        lw = continuation_logprobs(model, tok, dev, prefix, [f" {p['wrong']}" for p in ps], batch)
        rows += [{**p, "seed": s, "ok": bool(c > w), "margin": float(c - w)} for p, c, w in zip(ps, lc, lw)]
    acc = {}
    for d in (2, 3, 4):
        sel = [r for r in rows if r["digits"] == d]
        acc[f"acc_{d}digit"] = float(np.mean([r["ok"] for r in sel]))
        acc[f"margin_{d}digit"] = float(np.mean([r["margin"] for r in sel]))
    acc["acc_all"] = float(np.mean([r["ok"] for r in rows]))
    return acc


# ----------------------------------------------------------------------------- run / report

def run(which: str, device: str, batch: int) -> None:
    from src.geometry import GeometryConfig, _load_model, _resolve_device

    folder = OUT / "a34"
    folder.mkdir(parents=True, exist_ok=True)
    models = a34_models() if which == "a34" else all25_models()
    for m in models:
        path = folder / f"{m['name']}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        need_a3 = which == "a34" and "a3" not in done
        need_a4 = "a4" not in done
        if not (need_a3 or need_a4):
            continue
        dev = _resolve_device(device)
        model, tok = _load_model(GeometryConfig(model_name=m["repo"], model_revision=m["revision"],
                                                device=device, dtype="float32"), dev, None)
        model.eval()
        print(f"[e18-a34] {m['name']}", flush=True)
        if need_a3:
            done["a3"] = run_a3(model, tok, dev, batch)
        if need_a4:
            done["a4"] = run_a4(model, tok, dev, batch)
        path.write_text(json.dumps({**m, **done}, indent=1))
        del model


def report() -> dict:
    rows = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "a34").glob("*.json"))}
    res = {"models": rows}
    pairs_ = {}
    for name, r in rows.items():
        if r["recipe"] in ("dolma1_7", "dolma1_7-no-code") and "a3" in r:
            pairs_.setdefault(r["train_seed"], {})[r["recipe"]] = r
    a3 = {}
    for ts, v in pairs_.items():
        if len(v) == 2:
            c, n = v["dolma1_7"], v["dolma1_7-no-code"]
            a3[ts] = {"delta_code_ctx": c["a3"]["code"]["beta"] - n["a3"]["code"]["beta"],
                      "delta_text_ctx": c["a3"]["text"]["beta"] - n["a3"]["text"]["beta"],
                      "delta_acc_4digit": c["a4"]["acc_4digit"] - n["a4"]["acc_4digit"],
                      "delta_acc_all": c["a4"]["acc_all"] - n["a4"]["acc_all"]}
    res["paired"] = a3
    # A4 secondary: 25 recipes (seed default) vs robust beta
    tgt = REPO / "results/e16/beta_target.json"
    if tgt.exists():
        from scipy.stats import spearmanr

        beta = json.loads(tgt.read_text())
        xs = [(beta[r["recipe"]]["beta"], r["a4"]["acc_4digit"]) for r in rows.values()
              if r["train_seed"] == "default" and r["recipe"] in beta and "a4" in r]
        if len(xs) >= 10:
            b, a = np.array(xs).T
            res["a4_all25"] = {"n": len(xs), "spearman_beta_acc4": float(spearmanr(b, a)[0]),
                               "pearson_beta_acc4": float(np.corrcoef(b, a)[0, 1])}
            # the same test with α (exact seed-2 counts) in place of β
            import csv
            alpha = {r["recipe"]: r for r in csv.DictReader(open(REPO / "results/corpus_alpha_datadecide/alpha_seed2.csv"))}
            for key in ("alpha_ols", "alpha_mle"):
                xa = [(float(alpha[r["recipe"]][key]), r["a4"]["acc_4digit"]) for r in rows.values()
                      if r["train_seed"] == "default" and r["recipe"] in alpha and "a4" in r]
                al, ac = np.array(xa).T
                res["a4_all25"][f"spearman_{key}_acc4"] = float(spearmanr(al, ac)[0])
    (OUT / "a34_report.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report"))
    ap.add_argument("--models", default="a34", choices=("a34", "all25"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    if a.step == "run":
        run(a.models, a.device, a.batch)
    else:
        r = report()
        print(json.dumps({k: v for k, v in r.items() if k != "models"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
