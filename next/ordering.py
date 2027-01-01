"""Paired max/min contrasts on unseen numbers, conditional on plain competence."""

import random
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import binomtest


def design(pilot):
    rng = random.Random(270106 if pilot else 270206)
    for width in [2] if pilot else [3, 4]:
        values = rng.sample(range(10 ** (width - 1), 10**width), 16 if pilot else 384)
        for a, b in zip(values[::2], values[1::2]):
            for i, j in [(min(a, b), max(a, b)), (max(a, b), min(a, b))]:
                for op, word in [("max", "larger"), ("min", "smaller")]:
                    for style in ("plain", "joined", "spaced"):
                        p = f"{op}({i},{' ' if style == 'spaced' else ''}{j})="
                        if pilot:
                            p = "answer: " + p
                        if style == "plain":
                            p = (
                                f"The {word} of {i} and {j} is"
                                if not pilot
                                else f"Which is {word}, {i} or {j}? Answer:"
                            )
                        yield dict(
                            width=width,
                            pair=[min(a, b), max(a, b)],
                            first=i,
                            op=op,
                            style=style,
                            prompt=p,
                        )


def encode(tok, row):
    ids = lambda s: tok.encode(s, add_special_tokens=False).ids
    p = row["prompt"]
    base = ids(p)
    seqs = [
        ids(p + (" " if row["style"] == "plain" else "") + str(v) + "\n")
        for v in row["pair"]
    ]
    if any(s[: len(base)] != base for s in seqs) or any(
        a == b[: len(a)] for a, b in [seqs, seqs[::-1]]
    ):
        raise ValueError("ambiguous answer boundary")
    return len(base), seqs


@torch.inference_mode()
def score(model, tok, rows):
    groups = defaultdict(list)
    for row in rows:
        row["lp"] = [None, None]
        start, seqs = encode(tok, row)
        row["input_ids"] = seqs
        row["start"] = start
        for i, s in enumerate(seqs):
            groups[start, len(s)].append((row, i, s))
    for (start, _), group in groups.items():
        for j in range(0, len(group), 32):
            batch = group[j : j + 32]
            x = torch.tensor(
                [s for _, _, s in batch], device=next(model.parameters()).device
            )
            y = (
                model(input_ids=x[:, :-1], use_cache=False)
                .logits[:, start - 1 :]
                .float()
            )
            lp = y.log_softmax(-1).gather(-1, x[:, start:, None]).squeeze(-1).sum(-1)
            if not torch.isfinite(lp).all():
                raise ValueError("invalid log scores")
            for (row, i, _), v in zip(batch, lp.tolist()):
                row["lp"][i] = v
    for r in rows:
        a, b = r["lp"]
        r["win"] = int((b > a) if r["op"] == "max" else (a > b))
        r["mass"] = float(np.exp(a) + np.exp(b))


def summarize(rows, pilot):
    results = {}
    for width in sorted({r["width"] for r in rows}):
        for op in ["max", "min"]:
            d = {}
            key = f"{width}-{op}"
            for style in ["plain", "joined", "spaced"]:
                cells = [
                    r
                    for r in rows
                    if (r["width"], r["op"], r["style"]) == (width, op, style)
                ]
                if not cells:
                    continue
                pairs = [(r["pair"], r["first"]) for r in cells]
                if style == "plain":
                    ref = pairs
                if pairs != ref or len(set((tuple(a), b) for a, b in pairs)) != len(
                    pairs
                ):
                    raise ValueError("unpaired")
                d[style] = np.array([r["win"] for r in cells]).reshape(-1, 2)
                if style == "plain":
                    gate = bool((d[style].mean(0) >= 0.70).all())
                    results[key] = dict(
                        eligible=gate, n=len(d[style]), accuracy={}, mean_mass={}
                    )
                results[key]["accuracy"][style] = d[style].mean(0).tolist()
                results[key]["mean_mass"][style] = float(
                    np.mean([r["mass"] for r in cells])
                )
            if "joined" in d and gate and not pilot:
                delta = (d["spaced"] - d["joined"]).mean(1)
                boot = (
                    np.random.default_rng(270601)
                    .choice(delta, (10000, len(delta)))
                    .mean(1)
                )
                pos = int((delta > 0).sum())
                neg = int((delta < 0).sum())
                results[key].update(
                    delta=float(delta.mean()),
                    ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                    positive=pos,
                    negative=neg,
                    ties=len(delta) - pos - neg,
                    sign_p=binomtest(pos, pos + neg).pvalue if pos + neg else 1.0,
                )
    # Conservative 16-test Bonferroni family across four fixed checkpoints.
    for d in results.values():
        d["adjusted_sign_p"] = min(1.0, 16 * d.get("sign_p", 1.0))
    return results


def run(model, tokenizer, pilot, save):
    rows = list(design(pilot))
    plain = [r for r in rows if r["style"] == "plain"]
    score(model, tokenizer, plain)
    gates = summarize(plain, pilot)
    save("plain", dict(rows=plain, summary=gates))
    rest = [
        r
        for r in rows
        if r["style"] != "plain"
        and (pilot or gates[str(r["width"]) + "-" + r["op"]]["eligible"])
    ]
    score(model, tokenizer, rest)
    save("comparison", dict(rows=rest, summary=summarize(plain + rest, pilot)))
