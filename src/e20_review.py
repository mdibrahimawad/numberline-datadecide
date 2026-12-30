"""E20: experiments asked for by the second ARR review (exploratory unless noted).

    recipes   W3  robust beta of the 25 DataDecide 1B recipes with the plain-English (prose) and the
                  comma-plus-space (eqcsp) copy prompts, the same protocol as the joined prompt of E16.
    nexttok   W1  thousands-separator reading: after '...,35' (prompt cut before '='), how much probability
                  does the model put on another digit, by layout and by the digit count of n?
    corpus    W1  in the built training data: commas inside thousands-style numbers (12,345) vs. other
                  commas between digits (lists, arguments), per million tokens.
    controls  W8  non-numeric controls: letter strings in the same copy format, (a) with the token count of
                  the numerals of their band (the paper control), (b) all with the same token count.
                  |rho| between PC1 and band index, layers 5-11, median over prompt seeds; numerals as reference.
    probe     W6  fixed-direction beta with a probe fit on (a) prose, (b) a mix of four formats, (c) the same
                  format (fresh prompt seed), read out on eq / eqcsp / eqsemi / prose; plus the mean probe
                  output per band (predicted vs. true log n).

    python -m src.e20_review recipes --formats prose,eqcsp --device cuda
    python -m src.e20_review nexttok --models base,dd_code,base1b,dd_code1b --device cuda
    python -m src.e20_review corpus --runs control_s0,code_commajoin_s0
    python -m src.e20_review controls --models base,dd_code,base1b,dd_code1b --device cuda
    python -m src.e20_review probe --models base,dd_code,ckpt:control_s0 --device cuda
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

import numpy as np

from src.beta_fine import FORMATS, band, fit_continuous, last_token_states
from src.e18_stage_a import INSIDE_GROUPS, layer_range

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "e20"
SEEDS = (45, 46, 47)
ALIASES = {"base1b": "allenai/DataDecide-dolma1_7-no-code-1B@step69369-seed-default",
           "dd_code1b": "allenai/DataDecide-dolma1_7-1B@step69369-seed-default"}


def _load(spec: str, device: str):
    from src.e19_mech import load

    return load(ALIASES.get(spec, spec), device)


TAG = os.environ.get("E20_TAG", "")  # parallel jobs of one step write separate files


def _save(name: str, res: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}{'_' + TAG if TAG else ''}.json").write_text(json.dumps(res, indent=1))


def _update(name: str) -> dict:
    p = OUT / f"{name}{'_' + TAG if TAG else ''}.json"
    return json.loads(p.read_text()) if p.exists() else {}


# --------------------------------------------------------------------------- W3: 25 recipes, other prompts

def cmd_recipes(fmts: list[str], device: str, batch: int, only: list[str] | None) -> None:
    from src.beta_fine import run_model
    from src.e16_analysis import robust_beta

    src_dir = REPO / "results" / "beta_fine" / "step69369-seed-default"
    recipes = only or sorted(p.stem for p in src_dir.glob("*.npz"))
    target = json.loads((REPO / "results/e16/beta_target.json").read_text())
    recipes = [r for r in recipes if r in target]
    res = _update("recipes")
    for r in recipes:
        meta = json.loads((src_dir / f"{r}.json").read_text())
        model = tok = None
        for f in fmts:
            npz = OUT / "recipes" / f / f"{r}.npz"
            if not npz.exists():
                if model is None:
                    from src.geometry import GeometryConfig, _load_model, _resolve_device

                    dev = _resolve_device(device)
                    model, tok = _load_model(GeometryConfig(model_name=meta["model_name"], model_revision=meta["revision"],
                                                            device=device, dtype="float32"), dev, None)
                npz.parent.mkdir(parents=True, exist_ok=True)
                payload, arrays = run_model(meta["model_name"], meta["revision"], seeds=list(SEEDS), k=100, batch=batch,
                                            max_new=8, max_candidates=100, device=device, dtype="float32",
                                            old_layer=None, fmt=f, copy_filter=True, model_and_tokenizer=(model, tok))
                np.savez_compressed(npz.with_suffix(".tmp.npz"), **arrays)
                npz.with_suffix(".tmp.npz").rename(npz)
            res.setdefault(r, {"eq": target[r]["beta"]})[f] = robust_beta(npz)["beta"]
            print(f"[e20] recipes {r} {f}: {res[r][f]:.3f} (eq {res[r]['eq']:.3f})", flush=True)
            _save("recipes", res)
        del model


# --------------------------------------------------------------------------- W1: thousands-separator reading

def _digit_ids(tok) -> np.ndarray:
    """Vocabulary ids whose text starts with a digit (no leading space)."""
    vocab = tok.get_vocab()
    ids = [i for t, i in vocab.items() if re.match(r"^[0-9]", tok.convert_tokens_to_string([t]))]
    return np.array(sorted(ids))


def cmd_nexttok(models: list[str], fmts: list[str], device: str, batch: int, k: int = 200) -> None:
    import torch

    res = _update("nexttok")
    for m in models:
        model, tok, dev = _load(m, device)
        dig = torch.tensor(_digit_ids(tok), device=dev)
        eq_id = tok.convert_tokens_to_ids("=")
        out = {}
        for f in fmts:
            rows = {}
            for nd in (1, 2, 3, 4):
                rng = random.Random(1000 * nd + 7)
                ps = []
                for _ in range(k):
                    n = rng.randint(10 ** (nd - 1) if nd > 1 else 1, 10 ** nd - 1)
                    ctx = [rng.randint(0, 10_000) for _ in range(3)]
                    p = FORMATS[f](ctx, n)
                    assert p.endswith("="), (f, p)
                    ps.append(p[:-1])  # cut before '=': what does the model expect after n?
                pd, pe = [], []
                for p in ps:  # one prompt at a time: no padding, the last position is the next-token slot
                    ids = torch.tensor([tok(p, add_special_tokens=False)["input_ids"]], device=dev)
                    with torch.no_grad():
                        pr = torch.softmax(model(input_ids=ids).logits[0, -1].float(), -1)
                    pd.append(float(pr[dig].sum()))
                    pe.append(float(pr[eq_id]))
                rows[str(nd)] = {"p_digit": float(np.mean(pd)), "p_eq": float(np.mean(pe))}
            out[f] = rows
            print(f"[e20] nexttok {m} {f}: " + " ".join(f"{d}d p_digit={v['p_digit']:.3f} p_eq={v['p_eq']:.3f}"
                                                         for d, v in rows.items()), flush=True)
        res[m] = out
        _save("nexttok", res)
        del model


# --------------------------------------------------------------------------- W1: commas between digits in training data

THOUSANDS = re.compile(r"(?<![0-9,.])[0-9]{1,3}(?:,[0-9]{3})+(?![0-9]|,[0-9])")
DIGIT_COMMA_DIGIT = re.compile(r"(?<=[0-9]),(?=[0-9])")
DIGIT_COMMA_SPACE_DIGIT = re.compile(r"(?<=[0-9]), (?=[0-9])")


def cmd_corpus(runs: list[str], max_tokens: int) -> None:
    from src.e18_stage_b import SEQ, WORK, _tokenizer

    tok = _tokenizer()
    res = _update("corpus")
    for r in runs:
        path = WORK / "runs" / r / "train.bin"
        seqs = np.memmap(path, dtype=np.uint16, mode="r")
        n = min(max_tokens, len(seqs))
        rng = np.random.default_rng(0)
        starts = rng.choice(len(seqs) // SEQ, size=n // SEQ, replace=False) * SEQ  # random sequences
        thousands = joined = spaced = 0
        for s in starts:
            text = tok.decode(seqs[s:s + SEQ].tolist())
            thousands += sum(m.group(0).count(",") for m in THOUSANDS.finditer(text))
            joined += len(DIGIT_COMMA_DIGIT.findall(text))
            spaced += len(DIGIT_COMMA_SPACE_DIGIT.findall(text))
        per_m = 1e6 / (len(starts) * SEQ)
        res[r] = {"tokens": int(len(starts) * SEQ), "thousands_commas_per_M": thousands * per_m,
                  "digit_comma_digit_per_M": joined * per_m,
                  "other_digit_comma_digit_per_M": (joined - thousands) * per_m,
                  "digit_comma_space_digit_per_M": spaced * per_m,
                  "thousands_share_of_digit_comma_digit": thousands / joined if joined else float("nan")}
        print(f"[e20] corpus {r}: {res[r]}", flush=True)
        _save("corpus", res)


# --------------------------------------------------------------------------- W8: non-numeric controls

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _ntok(tok, s: str) -> int:
    return len(tok(s, add_special_tokens=False)["input_ids"])


def _letter_string(tok, rng: random.Random, n_tokens: int) -> str:
    for _ in range(10_000):
        s = "".join(rng.choice(LETTERS) for _ in range(rng.randint(n_tokens, 4 * n_tokens + 2)))
        if _ntok(tok, s) == n_tokens:
            return s
    raise RuntimeError(f"no letter string with {n_tokens} tokens")


def control_prompts(tok, seed: int, kind: str, k: int = 100) -> tuple[list[str], np.ndarray]:
    """Copy-format prompts whose targets are letters: 'numeral' -> real numbers (reference),
    'matched' -> letters with the token count of a numeral of the band, 'equal' -> letters of 2 tokens."""
    rng = random.Random(seed)
    ps, gs = [], []
    for g in INSIDE_GROUPS:
        for _ in range(k):
            n = rng.choice(band(g))
            if kind == "numeral":
                ctx = [rng.randint(0, 10_000) for _ in range(3)]
                ps.append(FORMATS["eq"](ctx, n))
            else:
                nt = _ntok(tok, str(n)) if kind == "matched" else 2
                tgt = _letter_string(tok, rng, nt)
                ctx = [_letter_string(tok, rng, _ntok(tok, str(rng.randint(0, 10_000)))) for _ in range(3)]
                ps.append(",".join(f"{c}={c}" for c in ctx) + f",{tgt}=")
            gs.append(g)
    return ps, np.array(gs, float)


def cmd_controls(models: list[str], device: str, batch: int) -> None:
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA

    res = _update("controls")
    for m in models:
        model, tok, dev = _load(m, device)
        out = {}
        for kind in ("numeral", "matched", "equal"):
            per_seed = []
            for s in SEEDS:
                ps, gs = control_prompts(tok, s, kind)
                st = last_token_states(model, tok, dev, ps, batch)
                rhos = [abs(spearmanr(PCA(n_components=1).fit_transform(st[layer].astype(np.float32))[:, 0], gs)[0])
                        for layer in layer_range(st.shape[0] - 1)]
                per_seed.append(float(np.mean(rhos)))
            out[kind] = {"abs_rho": float(np.median(per_seed)), "per_seed": per_seed}
        res[m] = out
        print(f"[e20] controls {m}: " + " ".join(f"{k} |rho|={v['abs_rho']:.3f}" for k, v in out.items()), flush=True)
        _save("controls", res)
        del model


# --------------------------------------------------------------------------- W6: probe readout

READ_FMTS = ("eq", "eqcsp", "eqsemi", "prose")


def cmd_probe(models: list[str], device: str, batch: int) -> None:
    from sklearn.linear_model import RidgeCV

    from src.e19_mech import prompts

    res = _update("probe")
    for m in models:
        model, tok, dev = _load(m, device)
        out = {}
        per_seed = []
        for s in SEEDS:
            train = {f: prompts(f, s + 100) for f in READ_FMTS}  # probe prompts: other seed than the readout
            test = {f: prompts(f, s) for f in READ_FMTS}
            st_tr = {f: last_token_states(model, tok, dev, train[f][0], batch) for f in READ_FMTS}
            st_te = {f: last_token_states(model, tok, dev, test[f][0], batch) for f in READ_FMTS}
            layers = layer_range(st_tr["eq"].shape[0] - 1)
            row = {}
            for ref in ("prose", "mix", "same"):
                for f in READ_FMTS:
                    betas, curves = [], []
                    for layer in layers:
                        if ref == "mix":
                            xr = np.concatenate([st_tr[g][layer][::4] for g in READ_FMTS]).astype(np.float32)
                            yr = np.concatenate([np.log10(train[g][1][::4]) for g in READ_FMTS])
                        else:
                            g = f if ref == "same" else "prose"
                            xr, yr = st_tr[g][layer].astype(np.float32), np.log10(train[g][1])
                        mu, sd = xr.mean(0), xr.std(0) + 1e-6
                        probe = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit((xr - mu) / sd, yr)
                        u = np.log10(test[f][1])
                        proj = probe.predict((st_te[f][layer].astype(np.float32) - mu) / sd)
                        betas.append(fit_continuous(u - 1, proj)[0])
                        bands = np.array([min(INSIDE_GROUPS, key=lambda g: abs(np.log10(n) - (1 + g / 3)))
                                          for n in test[f][1]])
                        curves.append([float(proj[bands == g].mean()) for g in INSIDE_GROUPS])
                    row[f"{ref}->{f}"] = {"beta": float(np.mean(betas)), "curve": np.mean(curves, 0).tolist()}
            per_seed.append(row)
        for key in per_seed[0]:
            out[key] = {"beta": float(np.median([r[key]["beta"] for r in per_seed])),
                        "curve": np.median([r[key]["curve"] for r in per_seed], 0).tolist(),
                        "true_log_n": [1 + g / 3 for g in INSIDE_GROUPS]}
        res[m] = out
        print(f"[e20] probe {m}: " + " ".join(f"{k} {v['beta']:.2f}" for k, v in out.items()), flush=True)
        _save("probe", res)
        del model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("recipes", "nexttok", "corpus", "controls", "probe"))
    ap.add_argument("--models", default="base,dd_code,base1b,dd_code1b")
    ap.add_argument("--formats", default="")
    ap.add_argument("--recipes", default="")
    ap.add_argument("--runs", default="control_s0,code_commajoin_s0,code_semijoin_s0")
    ap.add_argument("--max-tokens", type=int, default=30_000_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args(argv)
    models = a.models.split(",")
    if a.step == "recipes":
        cmd_recipes((a.formats or "prose,eqcsp").split(","), a.device, a.batch,
                    a.recipes.split(",") if a.recipes else None)
    elif a.step == "nexttok":
        cmd_nexttok(models, (a.formats or "eq,eqcsp,eqsemi").split(","), a.device, a.batch)
    elif a.step == "corpus":
        cmd_corpus(a.runs.split(","), a.max_tokens)
    elif a.step == "controls":
        cmd_controls(models, a.device, a.batch)
    else:
        cmd_probe(models, a.device, a.batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
