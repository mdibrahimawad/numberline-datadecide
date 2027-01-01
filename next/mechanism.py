"""P4. Behavior after bidirectional interventions. See mechanism.md for estimands."""

from contextlib import ExitStack

import numpy as np
import torch

# Frozen order. Excludes target and foil suffixes of the 264 ten-task blocks.
SUFFIXES = (
    458,
    395,
    765,
    648,
    719,
    714,
    138,
    610,
    634,
    925,
    562,
    814,
    665,
    424,
    357,
    742,
    365,
    392,
    838,
    176,
    839,
    484,
    531,
    564,
    339,
    842,
    526,
    453,
    575,
    499,
    607,
    377,
    668,
    817,
    421,
    411,
    378,
    368,
    785,
    431,
    423,
    656,
    843,
    652,
    189,
    370,
    380,
    493,
    794,
    693,
    958,
    515,
    434,
    417,
    314,
    943,
    664,
    778,
    399,
    529,
    888,
    101,
    970,
    221,
    337,
    376,
    364,
    982,
    594,
    605,
    959,
    903,
    187,
    612,
    557,
    825,
    927,
    124,
    787,
    358,
    150,
    163,
    347,
    500,
    846,
    893,
    185,
    650,
    391,
    684,
    269,
    596,
    155,
    774,
    210,
    113,
    717,
    868,
    233,
    882,
    962,
    812,
    533,
    887,
    157,
    239,
    710,
    530,
    478,
    374,
    624,
    333,
    175,
    523,
    876,
    576,
    658,
    697,
    110,
    743,
    502,
    722,
    240,
    503,
    141,
    449,
    861,
    242,
    153,
    632,
    567,
    258,
)


def design(tok, pilot):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    items = []
    for i, n in enumerate(SUFFIXES[:12] if pilot else SUFFIXES[12:]):
        p = i % 3 + 1
        w = 1000 * p + n
        demo = ["Counting up: 941, 942\n", "Counting up: 2059, 2060\n"]
        stem = "".join(demo[::-1] if i % 2 else demo) + "Counting up: "
        forms = [f"{p},{n}", f"{p};{n}", f"{p}, {n}", str(w), str(n)]
        prompts = [stem + x + "," for x in forms]
        a, b = ("X", "Y") if i % 2 else ("Y", "X")
        prompts += [x + f"\nA=A\nB=B\n{a}=" for x in prompts[:2]]
        ids = list(map(enc, prompts))
        candidates = [[f" {w + 1}\n", f" {n + 1}\n"]] * 5 + [[a + "\n", b + "\n"]] * 2
        tails = [list(map(enc, pair)) for pair in candidates]
        for prompt, head, answers, ends in zip(prompts, ids, candidates, tails):
            if any(enc(prompt + y) != head + e for y, e in zip(answers, ends)):
                raise ValueError("Candidate boundary")
            if ends[0] == ends[1]:
                raise ValueError("Candidate collision")
        pos = len(enc(stem + str(p)))
        digits = enc(str(n))
        for j, sep in enumerate(",;"):
            expected = enc(stem + str(p)) + enc(sep) + digits + enc(",")
            if (
                len(enc(sep)) != 1
                or ids[j] != expected
                or ids[j + 5][: len(expected)] != expected
                or pos < len(digits) + 2
            ):
                raise ValueError("Separator or suffix misalignment")
        if ids[0][pos] == ids[1][pos]:
            raise ValueError("Separator collision")
        items.append(dict(n=n, p=p, ids=ids, tails=tails, pos=pos, width=len(digits)))
    return items


def orthogonal(delta, seed):
    """Equal L2 norm per token. A random direction orthogonal to the applied edit."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(delta.shape, generator=rng, dtype=torch.float32).to(delta.device)
    d = delta.float()
    length = d.norm(dim=-1, keepdim=True)
    u = d / length.clamp_min(1e-20)
    z -= (z * u).sum(-1, keepdim=True) * u
    z *= length / z.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    torch.testing.assert_close(z.norm(dim=-1), length.squeeze(-1), rtol=1e-5, atol=1e-6)
    return z.to(delta.dtype)


def score(logits, x, start, end):
    # The model sees only x[:, :-1]. Right padding cannot affect earlier tokens.
    y = x[:, 1:]
    k = torch.arange(1, x.size(1), device=x.device)
    mask = (k >= start[:, None]) & (k < end[:, None])
    z = logits[mask].float()
    lp = z.gather(1, y[mask][:, None]).flatten() - z.logsumexp(1)
    return torch.zeros_like(y, dtype=lp.dtype).masked_scatter(mask, lp).sum(1)


def _capture(module, transforms, records):
    def hook(_, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.ndim != 3 or module in records:
            raise ValueError("Unexpected hook call or shape")
        records[module] = h
        if module not in transforms:
            return None
        new = transforms[module](h)
        if new.dtype != h.dtype or new.shape != h.shape:
            raise ValueError("Hook changed dtype or shape")
        return (new,) + output[1:] if isinstance(output, tuple) else new

    return hook


def _batch(model, items, forms, route=None):
    """Output per suffix, recipient (comma then semicolon), candidate (whole then suffix)."""
    device = next(model.parameters()).device
    core = model.model
    blocks = core.transformer.blocks if hasattr(core, "transformer") else core.layers
    rows = [(r, r["ids"][f], e) for r in items for f in forms for e in r["tails"][f]]
    start = torch.tensor([len(h) for _, h, e in rows], device=device)
    end = torch.tensor([len(h) + len(e) for _, h, e in rows], device=device)
    width = int(end.max())
    x = torch.tensor(
        [h + e + [0] * (width - len(h) - len(e)) for _, h, e in rows], device=device
    )
    modules = [blocks[0], blocks[1]]
    if route in ("attention", "mlp"):
        b = blocks[1]
        if hasattr(b, "attn_out"):
            modules.append(b.attn_out if route == "attention" else b.ff_out)
        else:
            modules.append(
                b.self_attn.o_proj if route == "attention" else b.mlp.down_proj
            )

    def forward(transforms):
        records = {}
        with ExitStack() as stack:
            for mod in modules if route else []:
                handle = mod.register_forward_hook(_capture(mod, transforms, records))
                stack.callback(handle.remove)
            logits = (
                core(input_ids=x[:, :-1], use_cache=False).logits
                if hasattr(core, "transformer")
                else model(input_ids=x[:, :-1], use_cache=False).logits
            )
            if route and set(records) != set(modules):
                raise ValueError("Missing intervention point")
            lp = score(logits, x, start, end).reshape(len(items), len(forms), 2)
            if not torch.isfinite(lp).all():
                raise ValueError("Nonfinite likelihood")
            return lp, records

    base, clean = forward({})
    result = {"clean": base}
    if not route:
        return result
    ix = torch.arange(len(rows), device=device)
    donor = ix ^ 2  # switch recipient, holding item and answer fixed
    sep = torch.tensor([r["pos"] for r, _, _ in rows], device=device)
    n = max(r["width"] for r in items)
    offsets = torch.arange(n, device=device)
    mask = (
        offsets < torch.tensor([r["width"] for r, _, _ in rows], device=device)[:, None]
    )
    token = sep[:, None] + 1 + offsets
    i, j = ix[:, None].expand_as(mask)[mask], token[mask]

    def replace(ii, jj, value):
        def edit(h):
            out = h.clone()
            out[ii, jj] = value
            return out

        return edit

    block, target = modules[0], modules[-1]
    identity = replace(ix, sep, clean[block][ix, sep])
    swap = replace(ix, sep, clean[block][donor, sep])
    result["identity"], _ = forward({block: identity})
    torch.testing.assert_close(result["identity"], base, rtol=1e-5, atol=2e-5)
    result["swap"], swapped = forward({block: swap})
    source = clean[target][i, j]
    perturbed = swapped[target][i, j]
    delta = source - perturbed
    result["norm"] = torch.stack(
        [
            chunk.reshape(2, 2, -1).float().norm(dim=-1)
            for chunk in delta.split([4 * r["width"] for r in items])
        ]
    )
    # Both teacher-forced candidates have identical prefixes. Use the same sham
    # for both, avoiding candidate-specific noise in the log-odds contrast.
    parts = []
    for r, chunk in zip(items, delta.split([4 * r["width"] for r in items])):
        pairs = chunk.reshape(2, 2, r["width"], -1)
        torch.testing.assert_close(pairs[:, 0], pairs[:, 1], rtol=1e-5, atol=2e-5)
        sham = orthogonal(pairs[:, 0], 40103 + r["n"])
        parts.append(sham[:, None].expand_as(pairs).reshape_as(chunk))
    noise = torch.cat(parts)
    earlier = j - sep[i] + 1
    for name, edit in [
        ("restore", replace(i, j, source)),
        ("orthogonal", replace(i, j, perturbed + noise)),
        ("earlier", replace(i, earlier, clean[target][i, earlier] + delta)),
    ]:
        result[name], _ = forward({block: swap, target: edit})
    result["inject"], _ = forward({target: replace(i, j, clean[target][donor[i], j])})
    return result


def collect(model, items, forms, route=None):
    batches = []
    for start in range(0, len(items), 6):
        output = _batch(model, items[start : start + 6], forms, route)
        batches.append({k: v.cpu().numpy().astype(float) for k, v in output.items()})
    return {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}


def odds(a):
    return a[..., 0] - a[..., 1]


def controls(plain, base):
    # plain order: whole, suffix. base order: comma, semicolon, spaced.
    delta = odds(plain) * [1, -1]
    mass = np.exp(base).sum(-1)
    if (mass > 1.00001).any():
        raise ValueError("Candidate mass exceeds one")
    wins = (delta > 0).mean(0)
    active = (np.abs(odds(base)) < 10).mean(0)
    mean_mass = mass.mean(0)
    return dict(
        accuracy=wins.tolist(),
        mean_mass=mean_mass.tolist(),
        unsaturated=active.tolist(),
        eligible=bool(
            wins.min() >= 0.7 and mean_mass.min() >= 0.001 and active.min() >= 0.2
        ),
    )


def analyze(scores, letters, suffixes=None):
    # Both columns oriented toward increased whole-vs-suffix preference under comma.
    clean, swap, restore = [odds(scores[k]) for k in ("clean", "swap", "restore")]
    sign = np.array([-1, 1])
    effects = {
        "native": sign * (clean[:, ::-1] - clean),
        "initial": sign * (swap - clean),
        "attenuation": sign * (swap - restore),
        "vs_sham": sign * (odds(scores["orthogonal"]) - restore),
        "vs_earlier": sign * (odds(scores["earlier"]) - restore),
        "closer": np.abs(swap - clean) - np.abs(restore - clean),
        "suffix_only": sign * (odds(scores["inject"]) - clean),
    }
    rng = np.random.default_rng(270904)
    if suffixes is None:
        suffixes = 2 * np.arange(len(clean))
    order = np.argsort(suffixes)
    clusters = np.split(
        order, np.where(np.diff(np.asarray(suffixes)[order]) > 1)[0] + 1
    )
    ix = rng.integers(len(clusters), size=(10000, len(clusters)))
    sizes = np.asarray(list(map(len, clusters)))[ix].sum(axis=1)
    report = {}
    for name, v in effects.items():
        dist = (
            np.stack([v[c].sum(axis=0) for c in clusters])[ix].sum(axis=1)
            / sizes[:, None]
        )
        report[name] = dict(
            mean=v.mean(0).tolist(),
            lo95=np.quantile(dist, 0.025, axis=0).tolist(),
            hi95=np.quantile(dist, 0.975, axis=0).tolist(),
            lower=np.quantile(dist, 0.05 / 4, axis=0).tolist(),
            by_order=[v[j::2].mean(0).tolist() for j in (0, 1)],
        )
    accuracy = {
        k: (odds(a) > 0).mean(0).tolist() for k, a in letters.items() if k != "norm"
    }
    minimum = np.asarray(list(accuracy.values())).min(axis=0)
    skill = bool(
        (minimum >= 0.7).all()
        and (np.array(accuracy["clean"]) - minimum <= 0.05 + 1e-9).all()
    )
    return dict(
        clusters=len(clusters),
        effects=report,
        letter_accuracy=accuracy,
        skill=skill,
        overshoot=((restore - clean) * (swap - clean) < 0).mean(0).tolist(),
        passed=bool(skill and all(min(t["lower"]) > 0 for t in report.values())),
    )


@torch.inference_mode()
def run(model, tokenizer, pilot, save):
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("P4 requires eval mode and float32")
    items = design(tokenizer, pilot)
    plain = collect(model, items, [3, 4])["clean"]
    base = collect(model, items, [0, 1, 2])["clean"]
    gate = controls(plain, base)
    out = dict(
        schema=1,
        pilot=pilot,
        items=items,
        plain=plain.tolist(),
        base=base.tolist(),
        gate=gate,
        routes={},
    )
    for route in ("residual", "attention", "mlp"):
        if not pilot and not gate["eligible"]:
            out["stop"] = "baseline control failure"
            break
        if (
            not pilot
            and route != "residual"
            and not out["routes"]["residual"]["summary"]["passed"]
        ):
            out["stop"] = "residual joint rule failed"
            break
        numbers = collect(model, items, [0, 1], route)
        letters = collect(model, items, [5, 6], route)
        np.testing.assert_allclose(numbers["clean"], base[:, :2], rtol=2e-5, atol=5e-5)
        summary = analyze(numbers, letters, [r["n"] for r in items])
        if pilot or route != "residual":
            summary["diagnostic_only"] = summary.pop("passed")
        out["routes"][route] = dict(
            summary=summary,
            numbers={k: v.tolist() for k, v in numbers.items()},
            letters={k: v.tolist() for k, v in letters.items()},
        )
    save("mechanism", out)
