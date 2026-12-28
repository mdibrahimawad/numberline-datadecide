"""E18 D1: how often does each recipe's training data put a number next to '='? (data side, CPU + network)

Stage C found the code/no-code gap mainly in the `c=c,…,n=` prompt: models without code compress numbers in
that format and are near-linear in plain English. D1 asks whether exposure to numbers next to '=' in the
training data predicts this, also in the 18 recipes without code. Pre-registration: PREREG_C3_D1.md.

For the first N E03 windows of every recipe (random training windows), every integer (NUM_RE, as in E16) is
classed by the bytes around it:
    after_eq    '=' (optionally one space) right before it, not '==', '<=', '>=', '!='
    before_eq   '=' (optionally one space) right after it, not '=='
    kv_list     after_eq and followed by ',', ';', '&' or a newline (x=5, / a=1&b=2)
    after_colon ':' (optionally one space) right before it
Counts are kept separately for code (starcoder) and text windows.

    python -m src.e18_eq_context run --windows 400 --threads 8     # all 25 recipes -> results/e18/d1/
    python -m src.e18_eq_context report                            # tests -> results/e18/d1_report.json
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "e18" / "d1"
CLASSES = ("numbers", "after_eq", "before_eq", "eq_any", "kv_list", "after_colon")
_AFTER_EQ = re.compile(rb"(?<![=<>!])= ?$")
_BEFORE_EQ = re.compile(rb"^ ?=(?!=)")
_KV_END = re.compile(rb"^[,;&\n\r]")
_AFTER_COLON = re.compile(rb": ?$")


def classify_doc(buf: bytes, acc: dict) -> None:
    from src.e16_cooccurrence import NUM_RE

    for m in NUM_RE.finditer(buf):
        s, e = m.start(), m.end()
        pre, post = buf[max(0, s - 3):s], buf[e:e + 3]
        a = bool(_AFTER_EQ.search(pre))
        b = bool(_BEFORE_EQ.search(post))
        acc["numbers"] += 1
        acc["after_eq"] += a
        acc["before_eq"] += b
        acc["eq_any"] += a or b
        acc["kv_list"] += a and bool(_KV_END.search(post))
        acc["after_colon"] += bool(_AFTER_COLON.search(pre))


def count_recipe(recipe: str, n_windows: int, threads: int) -> dict:
    from src.datadecide_sampling import split_documents
    from src.e16_cooccurrence import scope_of
    from src.e16_sweep import WINDOWS_ROOT, _fetch, _vocab

    out = OUT / f"{recipe}.json"
    if out.exists():
        return json.loads(out.read_text())
    vocab = _vocab(f"allenai/DataDecide-{recipe}-1B")
    windows = json.loads((WINDOWS_ROOT / recipe / "windows.json").read_text())[:n_windows]
    acc = {s: {c: 0 for c in CLASSES} | {"tokens": 0} for s in ("code", "text")}
    with ThreadPoolExecutor(threads) as ex:
        for w, toks in zip(windows, ex.map(_fetch, windows)):
            sc = acc[scope_of(w["path"])]
            sc["tokens"] += len(toks)
            for doc in split_documents(np.asarray(toks), "drop_partial_docs", w["at_file_start"], w["at_file_end"]):
                buf, _ = vocab.decode(doc)
                classify_doc(buf, sc)
    res = {"recipe": recipe, "windows": len(windows), **acc}
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"[d1] {recipe}: {res['text']['numbers'] + res['code']['numbers']} numbers", flush=True)
    return res


def metrics(r: dict) -> dict:
    tot = {c: r["code"][c] + r["text"][c] for c in (*CLASSES, "tokens")}
    out = {f"share_{c}": tot[c] / max(tot["numbers"], 1) for c in CLASSES[1:]}
    out.update({f"per_mtok_{c}": tot[c] / tot["tokens"] * 1e6 for c in CLASSES[1:]})
    out.update({f"text_share_{c}": r["text"][c] / max(r["text"]["numbers"], 1) for c in CLASSES[1:]})
    return out


def report() -> dict:
    from scipy.stats import spearmanr

    from src.e16_analysis import _family_and_code
    from src.e18_stage_a import robust_beta
    from src.e18_stage_c import BETA_DIR

    _, code = _family_and_code()
    rows = {p.stem: json.loads(p.read_text()) for p in OUT.glob("*.json")}
    rs = sorted(r for r in rows if r in code)
    beta_eq = {r: robust_beta(BETA_DIR / f"{r}.npz")["beta"] for r in rs}
    prose_dir = REPO / "results/e18/c/prose"
    beta_prose = {r: robust_beta(prose_dir / f"{r}__1B__default.npz")["beta"] for r in rs
                  if (prose_dir / f"{r}__1B__default.npz").exists()}
    m = {r: metrics(rows[r]) for r in rs}
    zero = [r for r in rs if code[r] == 0]
    res: dict = {"n": len(rs), "n_zero_code": len(zero), "metrics": m, "tests": {}}

    def resid(y, z):
        X = np.column_stack([np.ones(len(z)), z])
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]

    for key in m[rs[0]]:
        x = np.array([m[r][key] for r in rs])
        b = np.log10([beta_eq[r] for r in rs])
        c = np.array([code[r] for r in rs])
        t = {"spearman_all": float(spearmanr(x, b)[0]),
             "partial_code_r": float(np.corrcoef(resid(x, c), resid(b, c))[0, 1])}
        xz, bz = np.array([m[r][key] for r in zero]), np.log10([beta_eq[r] for r in zero])
        t["spearman_zero_code"], t["p_zero_code"] = map(float, spearmanr(xz, bz))
        pz = [r for r in zero if r in beta_prose]
        if len(pz) > 5:  # format penalty: log β_prose − log β_eq (how much more compressed '=' is)
            pen = np.log10([beta_prose[r] for r in pz]) - np.log10([beta_eq[r] for r in pz])
            t["spearman_zero_code_penalty"], t["p_zero_code_penalty"] = map(
                float, spearmanr([m[r][key] for r in pz], pen))
        res["tests"][key] = t
    (OUT.parent / "d1_report.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report"))
    ap.add_argument("--windows", type=int, default=400)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    if a.step == "run":
        from src.e16_sweep import all_recipes

        for r in all_recipes():
            count_recipe(r, a.windows, a.threads)
    else:
        res = report()
        print(json.dumps(res["tests"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
