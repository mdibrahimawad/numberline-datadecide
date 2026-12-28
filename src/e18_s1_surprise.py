"""E18 S1: how surprising are the numbers of each Stage B arm to the start model, and does that predict β?

Pre-registration: experiments/E18_code_causes/PREREG_S1.md. No training: the Stage B start model (no-code 300M)
reads documents of every arm (built exactly as for training seed 0) and we record, for every number, its
surprisal in bits (sum over the number's tokens of -log2 p(token | document so far)).

    E18B_WORK=/some/cache python -m src.e18_s1_surprise run [--arms control,code,...] [--device cpu]
    python -m src.e18_s1_surprise report      # -> results/e18/s1_report.json, results/e18/figures/fig_s1_*.png
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from src import e18_stage_b as B

OUT = B.REPO / "results" / "e18" / "s1"
MAXLEN = 1024
BUDGET = 60_000
N_WIN = 8
SEED = 0
LN2 = float(np.log(2))
PAIRS = (("code", "code_resample"), ("code", "code_nospecial"), ("control", "text_shuffle"),
         ("control", "text_codemix"), ("control", "text_eq"))


# --------------------------------------------------------------------------- #
# documents of one arm (same sources, transforms, pool and rng as training seed 0)
# --------------------------------------------------------------------------- #

_SRC_CACHE: dict = {}


def source_docs(src: str, tok) -> list[str]:
    """First documents (each cut to MAXLEN tokens) of 8 source windows, until BUDGET source tokens."""
    if src in _SRC_CACHE:
        return _SRC_CACHE[src]
    if src == "replay":
        ws = B.replay_windows()[::-1][:N_WIN]
    else:
        ws = B.sample_windows(B.CODE_PREFIX if src == "code" else B.MATH_PREFIX, N_WIN, seed=7 + SEED)
    out, total = [], 0
    for arr in B.fetch_all(ws):
        for d in B.docs(arr):
            t = tok.decode(d[:MAXLEN].tolist(), skip_special_tokens=False)
            if src == "math" and B.code_like(t):
                continue
            out.append(t)
            total += min(len(d), MAXLEN)
            if total >= BUDGET:
                break
        if total >= BUDGET:
            break
    _SRC_CACHE[src] = out
    return out


def arm_texts(arm: str, tok, pool) -> list[str]:
    rng = random.Random(1000 * B.ARMS.index(arm) + SEED)
    src = B.SOURCE[arm]
    if src is None:  # synthetic: same generator and rng as training
        out, total = [], 0
        while total < BUDGET:
            t = B.synth(arm, rng, pool, rng.randrange(20, 61))
            out.append(t)
            total += len(tok.encode(t, add_special_tokens=False).ids)
        return out
    texts = source_docs(src, tok)
    f = B.TRANSFORM.get(arm)
    return [f(t, rng, pool) for t in texts] if f else list(texts)


# --------------------------------------------------------------------------- #
# surprisal
# --------------------------------------------------------------------------- #

def number_records(text: str, offsets: list[tuple[int, int]], bits: np.ndarray) -> list[tuple]:
    """(order j, value, digits, surprisal bits, n tokens, first-token bits) for every number fully inside the
    tokenised part. bits[i] is the surprisal of token i."""
    starts = np.array([a for a, _ in offsets])
    ends = np.array([b for _, b in offsets])
    limit = ends[-1] if len(ends) else 0
    rec = []
    for j, m in enumerate(B.NUM.finditer(text)):
        if m.end() > limit:
            break
        idx = np.flatnonzero((starts < m.end()) & (ends > m.start()))
        if len(idx) == 0:
            continue
        rec.append((j, int(m.group(0)[:15]), len(m.group(0)), float(bits[idx].sum()), len(idx), float(bits[idx[0]])))
    return rec


def surprise_arm(arm: str, model, tok, pool, device, batch: int = 4) -> dict:
    import torch

    texts = arm_texts(arm, tok, pool)
    encs = [tok.encode(t, add_special_tokens=False) for t in texts]
    ids = [e.ids[:MAXLEN] for e in encs]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    rows, tok_bits, num_tok = [], [], []
    with torch.no_grad():
        for s in range(0, len(order), batch):
            idx = [i for i in order[s:s + batch] if ids[i]]
            if not idx:
                continue
            L = max(len(ids[i]) for i in idx) + 1
            x = torch.full((len(idx), L), B.EOS, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                x[r, 1:len(ids[i]) + 1] = torch.tensor(ids[i])
                mask[r, :len(ids[i]) + 1] = 1
            logits = model(input_ids=x.to(device), attention_mask=mask.to(device)).logits.float()
            lp = torch.log_softmax(logits[:, :-1], -1)
            got = lp.gather(-1, x[:, 1:].to(device).unsqueeze(-1)).squeeze(-1).cpu().numpy()
            for r, i in enumerate(idx):
                bits = -got[r, :len(ids[i])] / LN2
                offs = encs[i].offsets[:len(ids[i])]
                recs = number_records(texts[i], offs, bits)
                is_num = np.zeros(len(bits), bool)
                st = np.array([a for a, _ in offs])
                en = np.array([b for _, b in offs])
                for m in B.NUM.finditer(texts[i]):
                    is_num |= (st < m.end()) & (en > m.start())
                tok_bits.append(bits[~is_num])
                num_tok.append(int(is_num.sum()))
                rows += [(i,) + rr for rr in recs]
    a = np.array(rows, float) if rows else np.zeros((0, 7))
    other = np.concatenate(tok_bits) if tok_bits else np.zeros(0)
    n_tokens = int(sum(len(i) for i in ids))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{arm}.npz", doc=a[:, 0].astype(int), j=a[:, 1].astype(int), value=a[:, 2],
                        digits=a[:, 3].astype(int), bits=a[:, 4], ntok=a[:, 5].astype(int), first_bits=a[:, 6])
    summ = {"arm": arm, "docs": len(texts), "tokens": n_tokens, "numbers": int(len(a)),
            "numbers_per_1k_tokens": 1000 * len(a) / max(n_tokens, 1),
            "mean_number_bits": float(a[:, 4].mean()) if len(a) else None,
            "median_number_bits": float(np.median(a[:, 4])) if len(a) else None,
            "mean_number_token_bits": float(a[:, 4].sum() / a[:, 5].sum()) if len(a) else None,
            "mean_bits_3plus_digits": float(a[a[:, 3] >= 3, 4].mean()) if (a[:, 3] >= 3).any() else None,
            "share_0_or_1": float(np.isin(a[:, 2], (0, 1)).mean()) if len(a) else None,
            "mean_other_token_bits": float(other.mean()) if len(other) else None,
            "by_digits": {str(d): {"n": int((a[:, 3] == d).sum()) if d < 4 else int((a[:, 3] >= 4).sum()),
                                   "mean_bits": float(a[(a[:, 3] == d) if d < 4 else (a[:, 3] >= 4), 4].mean())}
                          for d in (1, 2, 3, 4) if len(a) and ((a[:, 3] == d) if d < 4 else (a[:, 3] >= 4)).any()},
            "sample": texts[0][:400]}
    (OUT / f"{arm}.json").write_text(json.dumps(summ, indent=1))
    return summ


def run(arms: list[str], device: str) -> None:
    import torch
    from src.geometry import GeometryConfig, _load_model

    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = B._tokenizer()
    pool = B.number_pool(tok)
    cfg = GeometryConfig(model_name=B.BASE_REPO, model_revision=B.BASE_REV, device=device, dtype="float32")
    model, _ = _load_model(cfg, torch.device(device), None)
    model.eval()
    for arm in arms:
        if (OUT / f"{arm}.json").exists():
            print(f"[s1] {arm}: done before", flush=True)
            continue
        t = time.time()
        s = surprise_arm(arm, model, tok, pool, device)
        print(f"[s1] {arm}: {s['numbers']} numbers, {s['tokens']} tokens, mean {s['mean_number_bits']} bits "
              f"({time.time() - t:.0f}s)", flush=True)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def _load(arm):
    z = np.load(OUT / f"{arm}.npz")
    return {k: z[k] for k in z.files}


def paired(a: str, b: str) -> dict:
    from scipy.stats import wilcoxon

    x, y = _load(a), _load(b)
    kx = {(d, j): v for d, j, v in zip(x["doc"], x["j"], x["bits"])}
    diff = np.array([v - kx[(d, j)] for d, j, v in zip(y["doc"], y["j"], y["bits"]) if (d, j) in kx])
    if len(diff) == 0:
        return {"n": 0}
    return {"n": int(len(diff)), "mean_diff_bits": float(diff.mean()), "median_diff_bits": float(np.median(diff)),
            "share_more_surprising": float((diff > 0).mean()),
            "wilcoxon_p": float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0}


def report() -> dict:
    from scipy.stats import spearmanr

    b2 = json.loads((B.REPO / "results" / "e18" / "b2_final.json").read_text())["arms"]
    s = {a: json.loads((OUT / f"{a}.json").read_text()) for a in B.ARMS if (OUT / f"{a}.json").exists()}
    c = s["control"]
    rows = {}
    for a, v in s.items():
        if a == "control":
            continue
        r = {"E": b2[a]["e_eq_mean"], "verdict": b2[a]["verdict"], "numbers": v["numbers"],
             "numbers_per_1k_tokens": v["numbers_per_1k_tokens"], "share_0_or_1": v["share_0_or_1"]}
        for key, out in (("mean_number_bits", "dS"), ("mean_number_token_bits", "dS_per_token"),
                         ("mean_bits_3plus_digits", "dS_3plus"), ("mean_other_token_bits", "d_other")):
            r[out] = None if v[key] is None else v[key] - c[key]
        rows[a] = r
    tests = {}
    use = [a for a in rows if rows[a]["dS"] is not None]
    for key in ("dS", "dS_per_token", "dS_3plus"):
        aa = [a for a in use if rows[a][key] is not None]
        rho = spearmanr([rows[a][key] for a in aa], [rows[a]["E"] for a in aa])
        tests[key] = {"arms": aa, "rho": float(rho.statistic), "p": float(rho.pvalue)}
    rho = tests["dS"]["rho"]
    tests["primary_verdict"] = "supported" if rho >= 0.6 else "against" if rho <= 0.2 else "inconclusive"
    pairs = {f"{a}->{b}": paired(a, b) for a, b in PAIRS if a in s and b in s}
    manip = [pairs.get("code->code_resample", {}), pairs.get("control->text_shuffle", {})]
    tests["manipulation_check"] = all(p.get("mean_diff_bits", 0) > 0 and p.get("wilcoxon_p", 1) < 0.01 for p in manip)
    tests["codemix_less_surprising_than_shuffle"] = (rows["text_codemix"]["dS"] < rows["text_shuffle"]["dS"]
                                                     if "text_codemix" in rows and "text_shuffle" in rows else None)
    res = {"control": {k: c[k] for k in ("mean_number_bits", "mean_number_token_bits", "mean_bits_3plus_digits",
                                         "mean_other_token_bits", "numbers", "share_0_or_1")},
           "arms": rows, "per_arm": s, "pairs": pairs, "tests": tests}
    (B.REPO / "results" / "e18" / "s1_report.json").write_text(json.dumps(res, indent=1))
    figure(res)
    return res


def figure(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.e18_b2_analysis import BLUE, GREY, GRID, INK, INK2, LABEL, CODE_LAYOUT

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    for a, r in res["arms"].items():
        if r["dS"] is None:
            continue
        ax.scatter(r["dS"], r["E"], s=42, color=BLUE if a in CODE_LAYOUT else GREY, edgecolor="white", lw=1.5, zorder=3)
        dx, dy, ha = {"code": (6, -11, "left"), "code_nospecial": (6, 4, "left"), "math": (6, -11, "left"),
                      "synth_count": (-6, 4, "right"), "text_codemix": (-6, 4, "right")}.get(a, (5, 3, "left"))
        ax.annotate(LABEL[a], (r["dS"], r["E"]), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                    color=INK2, ha=ha)
    t = res["tests"]["dS"]
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("number surprise vs control (bits per number, start model)", fontsize=9, color=INK2)
    ax.set_ylabel("change in β (eq), mean of 2 seeds", fontsize=9, color=INK2)
    ax.set_title(f"Number surprise vs β effect: Spearman ρ = {t['rho']:.2f} (n = {len(t['arms'])})",
                 fontsize=10, color=INK, loc="left")
    ax = axes[1]
    names = [k for k, p in res["pairs"].items() if p.get("n")]
    vals = [res["pairs"][k]["mean_diff_bits"] for k in names]
    ax.barh(range(len(names)), vals, color=GREY, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + (0.1 if v >= 0 else -0.1), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8.5, color=INK)
    ax.set_yticks(range(len(names)), [f"{LABEL[k.split('->')[1]]} (β effect {res['arms'][k.split('->')[1]]['E']:+.3f})" for k in names], fontsize=8.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("same number position: surprise after minus before (bits)", fontsize=9, color=INK2)
    ax.set_title("Moving numbers made them more surprising, also where β did not move", fontsize=10, color=INK, loc="left")
    for ax in axes:
        ax.grid(color=GRID, lw=0.7)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    p = B.REPO / "results" / "e18" / "figures" / "fig_s1_surprise.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arms", default=",".join(B.ARMS))
    r.add_argument("--device", default="cpu")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.arms.split(","), a.device)
    else:
        res = report()
        print(json.dumps(res["tests"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
