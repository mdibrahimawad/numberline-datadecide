"""P3. Controlled curvature and donor edits on frozen DataDecide models. See warp.md."""

import random
from collections import defaultdict
from itertools import combinations, permutations

import numpy as np
import torch

from src.acl_validation.geometry import profile
from src.beta_fine import FORMATS, band


def ids(tok, s):
    row = tok.encode(s, add_special_tokens=False).ids
    if tok.decode(row) != s:
        raise ValueError(s)
    return row


def design(tok, pilot):
    rng = random.Random(89144)
    taken = set().union(*(band(i) for i in range(10)))
    pairs = []
    # Unique digit multisets are resampling units. Candidate identity and recipient
    # are fully crossed within each pair. Never select on observed model scores.
    for digits in combinations("0123456789", 3):
        ns = [int("".join(p)) for p in permutations(digits) if p[0] != "0"]
        opts = [
            (x, y)
            for x in ns
            for y in ns
            if x < 500 <= y
            and x not in taken
            and y not in taken
            and len(ids(tok, str(x))) == len(ids(tok, str(y)))
        ]
        if opts:
            pairs.append(rng.choice(opts))
    rng.shuffle(pairs)
    taken.update(n for pair in pairs for n in pair)
    pairs = pairs[:6] if pilot else pairs[6:62]
    if len(pairs) != (6 if pilot else 56):
        raise ValueError("Insufficient matched pairs")
    train, check = [], []
    for k in (2, 3, 4):
        pool = sorted(set(range(10 ** (k - 1), 10**k)) - taken)
        random.Random(5700 + k).shuffle(pool)
        held = [16, 48, 48][k - 2]
        m = 4 if pilot else held
        for dest, demo, count, vals in [
            (
                train,
                2,
                12 if pilot else 256,
                pool[held + 4 : held + 16] if pilot else pool[held + 16 :],
            ),
            (check, 3, m, pool[held : held + 4] if pilot else pool[:held]),
        ]:
            for i in range(count):
                n = vals[i % len(vals)]
                dest.append(
                    (FORMATS["eq"](rng.sample(range(20000, 30000), demo), n), n)
                )

    def row(pair, target, ctx):
        text = FORMATS["eq"](ctx, target)
        return {
            "text": text,
            "answers": [str(a) + "," for a in pair],
            "label": pair.index(target),
        }

    task, other, letters = [], [], []
    for i, pair in enumerate(pairs):
        a, b = (rng.sample(range(20000, 30000), 3) for _ in range(2))
        for target in pair:
            task.append(row(pair, target, a))
            other.append(row(pair, target, b))
        for target in "AB":
            letters.append(row("AB", target, rng.sample("CDEFGHIJKLMNOPQRSTUVWXYZ", 3)))
    return train, check, task, other, letters


def panel(seed, pilot):
    rng = random.Random(seed + (500 if pilot else 0))
    out = []
    for g in range(10):
        for _ in range(4 if pilot else 100):
            n = rng.choice(band(g))
            out.append(
                (FORMATS["eq"]([rng.randint(0, 10000) for _ in range(3)], n), n, g)
            )
    return out


def decoder(x, y):
    # Ridge penalty fixed relative to average example energy, intercept unpenalized.
    x = np.asarray(x, float)
    z = x - x.mean(0)
    gram = z @ z.T
    penalty = 0.05 * np.trace(gram) / len(x)
    w = z.T @ np.linalg.solve(gram + penalty * np.eye(len(x)), y - np.mean(y))
    if not np.isfinite(w).all() or np.linalg.norm(w) < 1e-12:
        raise ValueError("No numerical decoder")
    return w, float(np.mean(y) - x.mean(0) @ w)


def validate(x, vals, fit):
    pred = x @ fit[0] + fit[1]
    y = np.log10(vals)
    stats = {}
    for k, m in [("all", np.ones(len(y), bool))] + [
        (str(k), (y >= k - 1) & (y < k)) for k in [2, 3, 4]
    ]:
        stats[k] = float(
            1 - np.sum((pred[m] - y[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
        )
    return stats, pred.tolist()


def warp(z, dose):
    if abs(dose) >= 1:
        raise ValueError("Requires strictly monotone warp")
    t = np.clip((z - 1) / 3, 0, 1)
    return z + 3 * dose * t * (1 - t)


def directions(w):
    axis = w / np.linalg.norm(w)
    rows = [axis]
    for seed in (330, 331):
        v = np.random.default_rng(seed).normal(size=len(w))
        v -= (v @ axis) * axis
        rows.append(v / np.linalg.norm(v))
    return rows


def edit(x, fit, dose, sham=0):
    w, b = fit
    z = x @ w + b
    return (warp(z, dose) - z)[:, None] * directions(w)[sham] / np.linalg.norm(w)


def hook(pos, dx, undo=False):
    def apply(mod, args, output):
        x = output[0].clone()
        delta = dx.to(device=x.device, dtype=x.dtype)
        if x[:, pos].shape != delta.shape:
            raise ValueError("Hook shape mismatch")
        x[:, pos] += delta
        if undo:
            x[:, pos] -= delta
        return (x,) + output[1:]

    return apply


@torch.inference_mode()
def infer(model, tok, rows, dx=None, offset=0, undo=False, scores=False):
    """Equal length teacher-forced batches. Edit at prompt end, never candidate end."""
    grouped = defaultdict(list)
    for i, row in enumerate(rows):
        pre = ids(tok, row["text"] if scores else row)
        for j, a in enumerate(row["answers"] if scores else [""]):
            seq = ids(tok, row["text"] + a) if scores else pre
            if scores and (seq[: len(pre)] != pre or len(seq) <= len(pre)):
                raise ValueError("Tokenizer crossed answer boundary")
            grouped[len(pre), len(seq)].append((i, j, seq))
    device = next(model.parameters()).device
    result = np.empty((len(rows), 2), np.float64) if scores else None
    for (start, length), block in grouped.items():
        for lo in range(0, len(block), 32):
            ii, jj, seq = zip(*block[lo : lo + 32])
            ix = list(ii)
            x = torch.tensor(seq, device=device)
            h = None
            if dx is not None:
                delta = torch.as_tensor(dx[ix], device=device)
                h = model.model.transformer.blocks[4].register_forward_hook(
                    hook(0 if offset == "first" else start - 1 + offset, delta, undo)
                )
            try:
                if scores:
                    logits = model.model(input_ids=x[:, :-1], use_cache=False).logits
                    relevant = logits[:, start - 1 :].float()
                    lp = relevant.gather(-1, x[:, start:, None]).squeeze(
                        -1
                    ) - relevant.logsumexp(-1)
                    result[ix, list(jj)] = lp.sum(-1).cpu().numpy()
                    del logits, relevant
                else:
                    hs = model.model(
                        input_ids=x,
                        use_cache=False,
                        output_hidden_states=True,
                        last_logits_only=True,
                    ).hidden_states
                    if len(hs) != 17:
                        raise ValueError("Requires 16 blocks")
                    v = (
                        torch.stack([u[:, -1] for u in hs[5:12]], 1)
                        .float()
                        .cpu()
                        .numpy()
                    )
                    if result is None:
                        result = np.empty((len(rows), *v.shape[1:]), np.float32)
                    result[ix] = v
                    del hs
            finally:
                if h is not None:
                    h.remove()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite result")
    return result


def curves(states, rows, fit):
    x = np.log10([r[1] for r in rows]) - 1
    g = np.array([r[2] for r in rows])
    records = []
    for l, v in enumerate(states.transpose(1, 0, 2), 5):
        z = v.astype(float) - v.mean(axis=0, dtype=float)
        # Exact leading singular triplet through the item Gram matrix.
        evals, q = np.linalg.eigh(z @ z.T)
        y = q[:, -1] * np.sqrt(evals[-1])
        pc = (y @ z) / evals[-1]
        p = profile(x, g, y[:, None])
        keep = {
            k: float(p[k])
            for k in ["beta", "p3", "r2", "bound_distance", "span", "rho"]
        }
        if not np.isfinite(list(keep.values())).all():
            raise ValueError("Degenerate PCA curve")
        records.append(
            dict(
                layer=l,
                **keep,
                converged=bool(p["converged"]),
                pc1=y.tolist(),
                gap=float(1 - evals[-2] / evals[-1]),
                abs_cos=float(abs(pc @ directions(fit[0])[0])) if l == 5 else None,
            )
        )
    return records


def summary(scores):
    d = scores[:, 1] - scores[:, 0]
    return {
        "logp": scores.tolist(),
        "mean_mass": float(np.exp(scores).sum(1).mean()),
        "accuracy": [float(np.mean(d[::2] < 0)), float(np.mean(d[1::2] > 0))],
        "mean_log_odds": float(d.mean()),
    }


def interval(d):
    # Recipient orientations travel together. One unique digit multiset per pair.
    pairs = d.reshape(-1, 2).mean(1)
    draws = np.random.default_rng(901).choice(pairs, (10000, len(pairs))).mean(1)
    return {
        "mean": float(pairs.mean()),
        "by_role": d.reshape(-1, 2).mean(0).tolist(),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "lower_bonferroni": float(np.quantile(draws, 0.05 / 4)),
    }


def contrasts(raw):
    odds = {k: v[:, 1] - v[:, 0] for k, v in raw.items()}
    shift = odds["up"] - odds["down"]
    sign = np.tile([1, -1], len(shift) // 2)
    out = {
        k: interval(shift - (odds[k + "up"] - odds[k + "down"]))
        for k in ("s1", "s2", "position")
    }
    out["direction"] = interval(shift)
    out["swap"] = interval(sign * (odds["swap"] - odds["swap_sham"]))
    out["same"] = interval(sign * (odds["same"] - odds["base"]))
    out["whole"] = interval(sign * (odds["whole"] - odds["base"]))
    return out


def geometry(model, tok, pilot, fit):
    result = {}
    for seed in [45] if pilot else [45, 46, 47]:
        rows = panel(seed, pilot)
        prompts = [r[0] for r in rows]
        base = infer(model, tok, prompts)
        vals = np.asarray([r[1] for r in rows])
        r2, predictions = validate(base[:, 0], vals, fit)
        result[str(seed)] = {
            "rows": rows,
            "base": curves(base, rows, fit),
            "calibration": r2,
            "predictions": predictions,
        }
        for name, dose in [("up", 0.20), ("down", -0.20)]:
            delta = edit(base[:, 0], fit, dose)
            changed = infer(model, tok, prompts, delta)
            np.testing.assert_allclose(
                changed[:, 0], base[:, 0] + delta, atol=2e-5, rtol=2e-5
            )
            result[str(seed)][name] = curves(changed, rows, fit)
            sham = infer(model, tok, prompts, edit(base[:, 0], fit, dose, 1))
            result[str(seed)]["s1" + name] = curves(sham, rows, fit)
    avg = {
        a: {
            k: float(
                np.median([np.mean([r[k] for r in s[a]]) for s in result.values()])
            )
            for k in ("beta", "p3")
        }
        for a in ("base", "up", "down", "s1up", "s1down")
    }
    stable = all(
        r["converged"]
        and r["bound_distance"] > 0.01
        and r["gap"] > 0.01
        and r["span"] > 0
        and r["r2"] > 0.5
        for s in result.values()
        for a in avg
        for r in s[a]
    )
    b, u, d = (avg[a] for a in ("base", "up", "down"))
    moved = (
        u["beta"] < b["beta"] < d["beta"]
        and u["p3"] > b["p3"] > d["p3"]
        and all(abs(u[k] - d[k]) > abs(avg["s1up"][k] - avg["s1down"][k]) for k in b)
    )
    calibrated = all(min(s["calibration"].values()) > 0 for s in result.values())
    return {
        "raw": result,
        "aggregate": avg,
        "stable": stable,
        "moved": bool(moved),
        "calibrated": calibrated,
    }


def run(model, tokenizer, pilot, save):
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("P3 requires eval FP32")
    tok = tokenizer
    train, check, task, other, letters = design(tok, pilot)
    fit = decoder(
        infer(model, tok, [r[0] for r in train])[:, 0], np.log10([r[1] for r in train])
    )
    val = infer(model, tok, [r[0] for r in check])[:, 0]
    r2, pred = validate(val, [r[1] for r in check], fit)
    x = infer(model, tok, [r["text"] for r in task])[:, 0].astype(float)
    w, b = fit
    z = x @ w + b
    true = np.log10([int(r["answers"][r["label"]][:-1]) for r in task])
    r2["task"] = float(1 - np.sum((z - true) ** 2) / np.sum((true - true.mean()) ** 2))

    def score(dx=None, offset=0, undo=False):
        return infer(model, tok, task, dx, offset, undo, scores=True)

    raw = {"base": score(), "noop": score(np.zeros_like(x))}
    np.testing.assert_allclose(raw["noop"], raw["base"], atol=1e-5, rtol=1e-5)
    letter = {"base": summary(infer(model, tok, letters, scores=True))}
    baseline = summary(raw["base"])
    gates = {
        "calibration": r2["all"] >= 0.5 and min(r2.values()) > 0,
        "copying": min(baseline["accuracy"]) >= 0.8 and baseline["mean_mass"] >= 0.1,
        "letters": min(letter["base"]["accuracy"]) >= 0.8,
    }
    record = {
        "pilot": pilot,
        "train": train,
        "validation": check,
        "validation_pred": pred,
        "r2": r2,
        "w": w.tolist(),
        "b": b,
        "task": task,
        "pred": z.tolist(),
        "baseline": baseline,
        "controls": letters,
        "letter_scores": letter,
        "gates": gates,
        "noop": summary(raw["noop"]),
        "status": "ineligible",
    }
    if not pilot and not all(gates.values()):
        save("warp", record)
        return
    geo = geometry(model, tok, pilot, fit)
    for name, dose in [("up", 0.2), ("down", -0.2)]:
        dx = edit(x, fit, dose)
        raw[name] = score(dx)
        raw["half" + name] = score(edit(x, fit, dose / 2))
        raw["position" + name] = score(dx, offset="first")
        for j in (1, 2):
            raw[f"s{j}" + name] = score(edit(x, fit, dose, j))
        raw["rescue" + name] = score(dx, undo=True)
        np.testing.assert_allclose(
            raw["rescue" + name], raw["base"], atol=2e-4, rtol=1e-4
        )
        letter[name] = summary(infer(model, tok, letters, dx, scores=True))
    whole = x[np.arange(len(x)) ^ 1] - x
    same = infer(model, tok, [r["text"] for r in other])[:, 0] - x
    axis, ortho, _ = directions(w)
    swap = (whole @ axis)[:, None]
    raw.update(
        whole=score(whole),
        same=score((same @ axis)[:, None] * axis),
        swap=score(swap * axis),
        swap_sham=score(swap * ortho),
        swap_restore=score(swap * axis, undo=True),
    )
    np.testing.assert_allclose(raw["swap_restore"], raw["base"], atol=2e-4, rtol=1e-4)
    effects = contrasts(raw)
    names = ("down", "halfdown", "base", "halfup", "up")
    trend = [summary(raw[k])["mean_log_odds"] for k in names]
    relative = np.linalg.norm(dx, axis=1) / np.linalg.norm(x, axis=1)
    gates.update(
        geometry=geo["stable"] and geo["moved"],
        panel_calibration=geo["calibrated"],
        small_edit=float(relative.max()) < 0.1,
        direction=all(
            effects[k]["lower_bonferroni"] > 0 and min(effects[k]["by_role"]) > 0
            for k in ("direction", "s1", "s2", "position")
        ),
        dose=bool(np.all(np.diff(trend) > 0)),
        letter_retention=all(
            all(
                a >= b - 0.05
                for a, b in zip(letter[k]["accuracy"], letter["base"]["accuracy"])
            )
            for k in ("up", "down")
        ),
    )
    record.update(
        geometry=geo,
        donors=other,
        rank_one_norm=np.abs(swap[:, 0]).tolist(),
        relative_norm=relative.tolist(),
        scores={k: summary(v) for k, v in raw.items()},
        effects=effects,
        status="pilot_only"
        if pilot
        else ("local_effect" if all(gates.values()) else "joint_rule_failed"),
    )
    save("warp", record)
