"""E19 behavioural link (exploratory): does a comma-joined pair hurt number comparison?

For random pairs (a, b) the model scores both answers after the prompt; correct if the larger (or smaller) number
gets the higher total log-probability. Formats differ only in what separates a and b:

    max_join   max(a,b)=        max_sp   max(a, b)=        min_join / min_sp   the same with min
    prose      The larger of a and b is

M1 (comma-join) predicts: no-code models do worse on *_join than *_sp, and code training (or comma-joined code)
shrinks that gap more than comma-spaced code does.

    python -m src.e19_behav --models base,dd_code,ckpt:control_s0,ckpt:code_s0 --device cuda
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np

from src.e19_mech import OUT, load

FORMATS = {
    "max_join": (lambda a, b: f"max({a},{b})=", max, ""),
    "max_sp": (lambda a, b: f"max({a}, {b})=", max, ""),
    "min_join": (lambda a, b: f"min({a},{b})=", min, ""),
    "min_sp": (lambda a, b: f"min({a}, {b})=", min, ""),
    "prose": (lambda a, b: f"The larger of {a} and {b} is", max, " "),
}
N_PAIRS = 600


def pairs(seed: int = 0) -> list[tuple[int, int]]:
    """Pairs with 1-4 digits each, a != b, both orders equally often."""
    rng = random.Random(seed)
    out = []
    while len(out) < N_PAIRS:
        a, b = (rng.randint(1, 10 ** rng.randint(1, 4) - 1) for _ in range(2))
        if a != b:
            out.append((a, b))
    return out


def score(model, tok, dev, prompts: list[str], conts: list[str], batch: int = 64) -> np.ndarray:
    """Total log-probability of each continuation given its prompt (prompt and continuation tokenized apart)."""
    import torch

    res = []
    for i in range(0, len(prompts), batch):
        ids, spans = [], []
        for p, c in zip(prompts[i:i + batch], conts[i:i + batch]):
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ci = tok(c, add_special_tokens=False)["input_ids"]
            ids.append(pi + ci)
            spans.append((len(pi), len(pi) + len(ci)))
        width = max(map(len, ids))
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        x = torch.tensor([s + [pad] * (width - len(s)) for s in ids], device=dev)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in ids], device=dev)
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=x, attention_mask=mask).logits.float(), -1)
        for r, (s, e) in enumerate(spans):
            tgt = x[r, s:e]
            res.append(float(logp[r, s - 1:e - 1].gather(-1, tgt[:, None]).sum()))
    return np.array(res)


def successor(model, tok, dev) -> dict:
    """Counting: `s,s+1,s+2,` -> s+3 vs distractors s+4, s+2, s+13 (same digit count where possible); joined vs spaced."""
    rng = random.Random(1)
    starts = [rng.randint(10 ** (d - 1), 10 ** d - 20) for d in (2, 3, 4) for _ in range(200)]
    out = {}
    for name, sep in (("succ_join", ","), ("succ_sp", ", ")):
        prompts = [sep.join(str(x) for x in (s, s + 1, s + 2)) + sep.rstrip() for s in starts]
        sp = " " if sep == ", " else ""
        cands = [3, 4, 2, 13]
        sc = np.stack([score(model, tok, dev, prompts, [f"{sp}{s + c}" for s in starts]) for c in cands], 1)
        ok = sc.argmax(1) == 0
        digits = np.array([len(str(s)) for s in starts])
        out[name] = {"acc": float(ok.mean()), **{f"acc_{d}d": float(ok[digits == d].mean()) for d in (2, 3, 4)}}
    return out


def evaluate(model, tok, dev) -> dict:
    ps = pairs()
    out = successor(model, tok, dev)
    for name, (fmt, pick, sp) in FORMATS.items():
        prompts = [fmt(a, b) for a, b in ps]
        right = score(model, tok, dev, prompts, [f"{sp}{pick(a, b)}" for a, b in ps])
        wrong = score(model, tok, dev, prompts, [f"{sp}{a if pick(a, b) == b else b}" for a, b in ps])
        ok = right > wrong
        same_len = np.array([len(str(a)) == len(str(b)) for a, b in ps])
        out[name] = {"acc": float(ok.mean()), "acc_same_digits": float(ok[same_len].mean()),
                     "acc_diff_digits": float(ok[~same_len].mean()), "margin": float(np.mean(right - wrong))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"behav{a.tag}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for m in a.models.split(","):
        if m in res:
            continue
        model, tok, dev = load(m, a.device)
        res[m] = evaluate(model, tok, dev)
        print(f"[e19b] behav {m}: " + ", ".join(f"{k} {v['acc']:.3f}" for k, v in res[m].items())
              + f", balanced join {(res[m]['max_join']['acc'] + res[m]['min_join']['acc']) / 2:.3f}"
              f" sp {(res[m]['max_sp']['acc'] + res[m]['min_sp']['acc']) / 2:.3f}", flush=True)
        path.write_text(json.dumps(res, indent=1))
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
