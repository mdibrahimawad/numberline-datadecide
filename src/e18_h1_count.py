"""E18 H1: does the `=` compression show in behaviour? Next-number continuation by format.

Prompts (per β band g = 0..9, 100 start values a per band and prompt seed, seeds 45-47):
    eq     "x=a, x=a+1, x=a+2, x="
    prose  "a, then a+1, then a+2, then"
Greedy continuation, first integer; correct if it equals a+3. Also |log10(pred / (a+3))| for wrong answers.
Models: the C3 set (A1 pairs at 300M, 750M, 1B, and the 25 recipes). Pre-registration: PREREG_C4_H1.md.

    python -m src.e18_h1_count run --device cuda
    python -m src.e18_h1_count report
"""

from __future__ import annotations

import argparse
import json
import math
import random

import numpy as np

from src.e18_stage_a import OUT

FORMATS = {"eq": lambda a: f"x={a}, x={a + 1}, x={a + 2}, x=",
           "prose": lambda a: f"{a}, then {a + 1}, then {a + 2}, then"}
SEEDS = (45, 46, 47)
K = 100


def prompts(fmt: str, seed: int) -> list[tuple[int, int, str]]:
    from src.beta_fine import N_GROUPS, band

    rng = random.Random(seed)
    return [(g, a, FORMATS[fmt](a)) for g in range(N_GROUPS) for a in (rng.choice(band(g)) for _ in range(K))]


def run(device: str, batch: int) -> None:
    from src.beta_fine import generate_first_integers
    from src.e18_stage_c import model_jobs
    from src.geometry import GeometryConfig, _load_model, _resolve_device

    folder = OUT / "h1"
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    for j in model_jobs("c3"):
        out = folder / f"{j['name']}.json"
        if out.exists() or j["name"] in seen:
            continue
        seen.add(j["name"])
        print(f"[h1] {j['name']}", flush=True)
        dev = _resolve_device(device)
        model, tok = _load_model(GeometryConfig(model_name=j["repo"], model_revision=j["revision"], device=device,
                                                dtype="float32"), dev, None)
        model.eval()
        res = {**j, "formats": {}}
        for fmt in FORMATS:
            rows = []
            for s in SEEDS:
                ps = prompts(fmt, s)
                got = generate_first_integers(model, tok, dev, [p for _, _, p in ps], 8, batch)
                rows += [(g, a + 3, v) for (g, a, _), (v, _) in zip(ps, got)]
            per = {}
            for g in range(10):
                r = [(t, v) for gg, t, v in rows if gg == g]
                wrong = [abs(math.log10(v / t)) for t, v in r if v not in (None, t) and v > 0]
                per[str(g)] = {"acc": float(np.mean([v == t for t, v in r])),
                               "log_err_wrong": float(np.median(wrong)) if wrong else 0.0,
                               "n_wrong": len(wrong)}
            res["formats"][fmt] = per
        out.write_text(json.dumps(res, indent=1))
        del model


def report() -> dict:
    from src.e18_stage_a import jobs as a1_jobs

    rows = {p.stem: json.loads(p.read_text()) for p in (OUT / "h1").glob("*.json")}
    big = ("7", "8", "9")  # 4-digit bands
    acc = {n: {f: float(np.mean([r["formats"][f][g]["acc"] for g in big])) for f in FORMATS} for n, r in rows.items()}
    pairs = {}
    for j in a1_jobs("a1"):
        if j["size"] in ("300M", "750M", "1B"):
            pairs.setdefault(f"{j['size']}|{j['train_seed']}", {})[j["recipe"]] = acc.get(j["name"])
    diff = {k: {f: v["dolma1_7"][f] - v["dolma1_7-no-code"][f] for f in FORMATS}
            for k, v in pairs.items() if v.get("dolma1_7") and v.get("dolma1_7-no-code")}
    res = {"acc_4digit": acc, "pair_diff_4digit": diff,
           "n_pairs_code_better": {f: int(sum(d[f] > 0 for d in diff.values())) for f in FORMATS},
           "n_pairs": len(diff)}
    (OUT / "h1_report.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("run", "report"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args(argv)
    if a.step == "run":
        run(a.device, a.batch)
    else:
        res = report()
        print(json.dumps({k: v for k, v in res.items() if k != "acc_4digit"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
