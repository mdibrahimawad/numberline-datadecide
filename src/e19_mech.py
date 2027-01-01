"""E19 (exploratory): what in the model makes the packed `c=c,n=` prompt compressed?

Three measurements on fixed prompts (no copy filter, the same prompts for every model):

    leak       PC1 at the last token ~ log n (+ log c3) (+ log c1). M1 (comma-join) says the previous number c3,
               which touches n through the comma, leaks into PC1 in no-code models; c1 (far away) is the control.
    fixeddir   beta along a fixed direction: a ridge probe for log n fit on plain-English prompts of the same
               model, applied to the packed prompt's states. If beta recovers, the number line is still there but
               is not the main direction of variance.
    transplant start model (no-code 300M) with parts copied from a trained checkpoint (embeddings, attention,
               MLP, blocks of 4 layers); beta_eq of each hybrid.

    python -m src.e19_mech leak --models base,dd_code,ckpt:code_s0 --device cuda
    python -m src.e19_mech transplant --donor code_s0 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

from src.beta_fine import FORMATS, band, fit_continuous, last_token_states
from src.e18_stage_a import INSIDE_GROUPS, layer_range

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / os.environ.get("E19_OUT", "results/e19")
BASE = ("allenai/DataDecide-dolma1_7-no-code-300M", "step45787-seed-default")
DD_CODE = ("allenai/DataDecide-dolma1_7-300M", "step45787-seed-default")
BASE_1B = ("allenai/DataDecide-dolma1_7-no-code-1B", "step69369-seed-default")
CKPT = Path("/workspace/e18b/ckpt")
SEEDS = tuple(int(s) for s in os.environ.get("E19_SEEDS", "45,46,47").split(","))  # E21: 45..49
K = 150  # prompts per inside group per seed


def prompts(fmt: str, seed: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Fixed prompts: n from the 6 inside bands, 3 random context numbers; returns prompts, n, ctx[:, 3]."""
    rng = random.Random(seed)
    ps, ns, cs = [], [], []
    for g in INSIDE_GROUPS:
        for _ in range(K):
            n = rng.choice(band(g))
            ctx = [rng.randint(0, 10_000) for _ in range(3)]
            ps.append(FORMATS[fmt](ctx, n))
            ns.append(n)
            cs.append(ctx)
    return ps, np.array(ns, float), np.array(cs, float)


def load(spec: str, device: str):
    import torch

    from src.geometry import GeometryConfig, _load_model, _resolve_device

    dev = _resolve_device(device)
    if spec.startswith("ckpt:"):  # name:tag, default tag t100
        name, _, tag = spec[5:].partition("/")
        base = BASE_1B if name.endswith("_1B") else BASE  # 1B runs continue the no-code 1B model
        cfg = GeometryConfig(model_name=base[0], model_revision=base[1], device=device, dtype="float32")
        model, tok = _load_model(cfg, dev, None)
        from safetensors.torch import load_file

        sd = {}
        for f in sorted((CKPT / name / (tag or "t100")).glob("*.safetensors")):
            sd.update(load_file(str(f)))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and all("ff_out" in m or "wte" in m for m in missing), (missing, unexpected)
        if missing:  # tied weights are not stored twice
            model.tie_weights()
        return model.eval(), tok, dev
    repo, rev = {"base": BASE, "dd_code": DD_CODE}.get(spec, (spec, None))
    if "@" in repo:  # repo@revision, e.g. EleutherAI/pythia-1.4b@step16000
        repo, rev = repo.split("@", 1)
    import os

    dtype = os.environ.get("E19_DTYPE", "float32")  # bfloat16 for 30B+ models
    cfg = GeometryConfig(model_name=repo, model_revision=rev, device=device, dtype=dtype,
                         device_map=os.environ.get("E19_DEVICE_MAP") or None)
    model, tok = _load_model(cfg, dev, None)
    return model.eval(), tok, dev


def _pc1(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    from sklearn.decomposition import PCA

    pc = PCA(n_components=1).fit_transform(x.astype(np.float32))[:, 0]
    return pc if np.corrcoef(pc, u)[0, 1] >= 0 else -pc


def _r2(y: np.ndarray, cols: list[np.ndarray]) -> float:
    X = np.column_stack([np.ones_like(y)] + cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return float(1 - (r @ r) / ((y - y.mean()) @ (y - y.mean())))


def leak_one(model, tok, dev, fmt: str, batch: int = 256) -> dict:
    rows = []
    for s in SEEDS:
        ps, n, ctx = prompts(fmt, s)
        st = last_token_states(model, tok, dev, ps, batch)
        u = np.log10(n)
        l3, l1 = np.log10(ctx[:, 2] + 1), np.log10(ctx[:, 0] + 1)
        per = []
        for layer in layer_range(st.shape[0] - 1):
            pc = _pc1(st[layer], u)
            base = _r2(pc, [u])
            per.append({"beta": fit_continuous(u - 1, pc)[0], "r2_n": base,
                        "dr2_c3": _r2(pc, [u, l3]) - base, "dr2_c1": _r2(pc, [u, l1]) - base,
                        "r2_c3_alone": _r2(pc, [l3])})
        rows.append({k: float(np.mean([p[k] for p in per])) for k in per[0]})
    return {k: float(np.median([r[k] for r in rows])) for k in rows[0]}


def transfer_metrics(predicted, observed):
    """Legacy r2_transfer is squared correlation. Predictive R² also checks calibration."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if observed.shape != predicted.shape or not np.ptp(observed):
        raise ValueError("Transfer needs aligned, varying targets")
    corr2 = float(np.corrcoef(predicted, observed)[0, 1] ** 2)
    r2 = 1 - np.sum((predicted - observed)**2) / np.sum((observed - observed.mean())**2)
    return {"r2_transfer": corr2, "transfer_corr_squared": corr2, "transfer_predictive_r2": float(r2)}


def fixeddir_one(model, tok, dev, fmt: str = "eq", ref: str = "prose", batch: int = 256) -> dict:
    from sklearn.linear_model import RidgeCV

    out = []
    for s in SEEDS:
        pr, nr, _ = prompts(ref, s + 100)
        pe, ne, _ = prompts(fmt, s)
        sr = last_token_states(model, tok, dev, pr, batch)
        se = last_token_states(model, tok, dev, pe, batch)
        per = []
        for layer in layer_range(sr.shape[0] - 1):
            xr, xe = sr[layer].astype(np.float32), se[layer].astype(np.float32)
            mu, sd = xr.mean(0), xr.std(0) + 1e-6
            probe = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit((xr - mu) / sd, np.log10(nr))
            proj = probe.predict((xe - mu) / sd)
            per.append({"beta_fixed": fit_continuous(np.log10(ne) - 1, proj)[0],
                        **transfer_metrics(proj, np.log10(ne)),
                        "beta_pc1": fit_continuous(np.log10(ne) - 1, _pc1(xe, np.log10(ne)))[0]})
        out.append({k: float(np.mean([p[k] for p in per])) for k in per[0]})
    return {**{k: float(np.median([r[k] for r in out])) for k in out[0]}, "per_seed": out, "seeds": list(SEEDS)}


def cmd_leak(models: list[str], fmts: list[str], device: str, tag: str = "", fixed_fmts: tuple = ("eq",)) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"leak{tag}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for m in models:
        model, tok, dev = load(m, device)
        res.setdefault(m, {})
        for f in fmts:
            res[m][f] = leak_one(model, tok, dev, f)
            print(f"[e19] leak {m} {f}: {res[m][f]}", flush=True)
        for f in fixed_fmts:  # same prose probe, read out on each format: stable at 7B+ where PC1 fits blow up
            res[m][f"fixeddir_{f}_from_prose"] = fixeddir_one(model, tok, dev, fmt=f)
            print(f"[e19] fixeddir {m} {f}: {res[m][f'fixeddir_{f}_from_prose']}", flush=True)
        path.write_text(json.dumps(res, indent=1))
        del model
    return res


def _blocks(model):
    m = model.model if hasattr(model, "model") else model
    return m.transformer.blocks if hasattr(m, "transformer") else m.layers


def patch_one(model, tok, dev, donor_fmt: str = "eqsemi", batch: int = 128) -> dict:
    """Residual patching (exploratory): run the packed `eq` prompt, and at the output of block L replace the states
    at the positions of n's digits ("num"), of the separator before n ("sep"), or both, with those from the same
    prompt with `donor_fmt` separators (same n, same context, same token count). beta of PC1 of the final `=`
    state at a fixed late layer (the last analysis layer), for every L before it."""
    import torch

    blocks = _blocks(model)
    n_layers = len(blocks)
    late = layer_range(n_layers).stop - 1  # hidden_states index
    res = {"late_layer": late, "beta": {}}
    for s in SEEDS:
        pe, n, _ = prompts("eq", s)
        pd, _, _ = prompts(donor_fmt, s)
        enc = lambda p: tok(p, add_special_tokens=False)["input_ids"]
        rows = []
        for a, b, nn in zip(pe, pd, n):
            ia, ib, m = enc(a), enc(b), len(enc(f"{int(nn)}="))
            if len(ia) == len(ib) and ia[-m:] == ib[-m:] and ia[-m - 1] != ib[-m - 1]:
                rows.append((ia, ib, m, nn))
        groups: dict = {}
        for r in rows:
            groups.setdefault((len(r[0]), r[2]), []).append(r)
        conds = ["none", "donor"] + [f"{w}@{L}" for w in ("num", "sep", "both") for L in range(late)]
        states = {c: [] for c in conds}
        us = []
        for (length, m), rs in groups.items():
            for i in range(0, len(rs), batch):
                chunk = rs[i:i + batch]
                xa = torch.tensor([r[0] for r in chunk], device=dev)
                xb = torch.tensor([r[1] for r in chunk], device=dev)
                us += [np.log10(r[3]) for r in chunk]
                with torch.no_grad():
                    ha = model(input_ids=xa, output_hidden_states=True, use_cache=False).hidden_states
                    hb = model(input_ids=xb, output_hidden_states=True, use_cache=False).hidden_states
                    states["none"].append(ha[late][:, -1].float().cpu().numpy())
                    states["donor"].append(hb[late][:, -1].float().cpu().numpy())
                    pos = {"num": list(range(length - m, length - 1)), "sep": [length - m - 1],
                           "both": list(range(length - m - 1, length - 1))}
                    for w, ps in pos.items():
                        for L in range(late):
                            src = hb[L + 1][:, ps]

                            def hook(mod, inp, out, src=src, ps=ps):
                                h = out[0] if isinstance(out, tuple) else out
                                h = h.clone()
                                h[:, ps] = src.to(h.dtype)
                                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

                            hd = blocks[L].register_forward_hook(hook)
                            try:
                                hs = model(input_ids=xa, output_hidden_states=True, use_cache=False).hidden_states
                            finally:
                                hd.remove()
                            states[f"{w}@{L}"].append(hs[late][:, -1].float().cpu().numpy())
        u = np.array(us)
        for c in conds:
            x = np.concatenate(states[c])
            res["beta"].setdefault(c, []).append(float(fit_continuous(u - 1, _pc1(x, u))[0]))
        res.setdefault("n_prompts", []).append(len(u))
    res["beta"] = {c: float(np.median(v)) for c, v in res["beta"].items()}
    return res


def cmd_patch(models: list[str], device: str, donor_fmt: str, tag: str = "") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"patch{tag}.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for m in models:
        model, tok, dev = load(m, device)
        res[m] = patch_one(model, tok, dev, donor_fmt)
        b = res[m]["beta"]
        print(f"[e19] patch {m}: none {b['none']:.3f} donor {b['donor']:.3f} "
              + " ".join(f"num@{L} {b[f'num@{L}']:.2f}" for L in range(res[m]['late_layer'])), flush=True)
        path.write_text(json.dumps(res, indent=1))
        del model
    return res


GROUPS = {
    "emb": lambda n: ".wte." in n,
    "attn_all": lambda n: any(k in n for k in (".att_proj.", ".attn_out.", ".attn_norm.")),
    "mlp_all": lambda n: any(k in n for k in (".ff_proj.", ".ff_out.", ".ff_norm.")) and ".blocks." in n,
    **{f"blocks_{a}-{a + 3}": (lambda a: lambda n: any(f".blocks.{i}." in n for i in range(a, a + 4)))(a)
       for a in (0, 4, 8, 12)},
    **{f"attn_{a}-{a + 3}": (lambda a: lambda n: any(f".blocks.{i}." in n for i in range(a, a + 4)) and any(
        k in n for k in (".att_proj.", ".attn_out.", ".attn_norm.")))(a) for a in (0, 4, 8, 12)},
    "all": lambda n: True,
}


def cmd_transplant(donor: str, device: str, fmts: list[str]) -> dict:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"transplant_{donor.replace('/', '_')}.json"
    model, tok, dev = load("base", device)
    base_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    dmodel, _, _ = load(f"ckpt:{donor}", device)
    donor_sd = {k: v.detach().clone() for k, v in dmodel.state_dict().items()}
    del dmodel
    moved = {k: float((donor_sd[k] - base_sd[k]).norm() / (base_sd[k].norm() + 1e-12)) for k in base_sd}
    res = {"relative_weight_change": moved, "beta": {}}
    for name in ["none", *GROUPS]:
        sel = (lambda n: False) if name == "none" else GROUPS[name]
        with torch.no_grad():
            model.load_state_dict({k: (donor_sd[k] if sel(k) else base_sd[k]) for k in base_sd})
        res["beta"][name] = {f: leak_one(model, tok, dev, f) for f in fmts}
        print(f"[e19] transplant {donor} {name}: " + ", ".join(
            f"{f} β={res['beta'][name][f]['beta']:.3f}" for f in fmts), flush=True)
        path.write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("leak", "transplant", "patch"))
    ap.add_argument("--models", default="base,dd_code")
    ap.add_argument("--formats", default="eq,eqsemi,eqnl,prose")
    ap.add_argument("--donor", default="code_s0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="", help="suffix of the leak output file (parallel jobs)")
    ap.add_argument("--donor-format", default="eqsemi")
    ap.add_argument("--fixed-formats", default="eq", help="formats read out along the prose probe")
    a = ap.parse_args(argv)
    fmts = [f for f in a.formats.split(",") if f]  # "" = fixed-direction readouts only
    if a.step == "leak":
        cmd_leak(a.models.split(","), fmts, a.device, a.tag, tuple(a.fixed_formats.split(",")))
    elif a.step == "patch":
        cmd_patch(a.models.split(","), a.device, a.donor_format, a.tag)
    else:
        cmd_transplant(a.donor, a.device, fmts[:2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
