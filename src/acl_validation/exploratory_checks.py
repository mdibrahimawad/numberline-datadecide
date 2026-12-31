"""Run from the canonical repository root. Reads saved tables and probe outputs only."""

import csv
import gzip
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

R = Path("results/acl_validation")


def read(f):
    return list(csv.DictReader(open(R / f)))


def ci(x):
    x = np.asarray(x)
    return np.round(
        [
            x.mean(),
            *t.interval(
                0.95, len(x) - 1, loc=x.mean(), scale=x.std(ddof=1) / len(x) ** 0.5
            ),
        ],
        5,
    )


print(
    "EXPLORATORY ONLY. Proxy slope of three-digit-specific separator response vs log10(prefix)."
)
for kind in ("frozen", "review_controls"):
    d = R / "runpod" / kind
    main = kind == "frozen"
    raw = gzip.open(d / ("inputs.jsonl.gz" if main else "design.gz")).read()
    rows = [json.loads(x) for x in raw.splitlines()] if main else json.loads(raw)
    byseed = defaultdict(list)
    for r in rows:
        if "panel" in r:
            byseed[r["seed"]].append(r)
    for size in ("300M", "1B"):
        z = np.load(
            d / (("scores_" if main else "public_") + size + ".npz"), allow_pickle=False
        )
        slopes = defaultdict(list)
        for seed, rs in byseed.items():
            vals = [z[f"{a}_{seed}"].mean(0)[600:] for a in ("no_code", "code")]
            groups = defaultdict(dict)
            for r, u, v in zip(rs, *vals, strict=True):
                p = int(re.search(r"=(\d+)[,;]\d+=$", r["prompt"])[1])
                assert len(str(p)) == r["k"]
                groups[r["panel"], r["k"], r["row"], p][r["band"], r["sep"]] = u - v
            panels = defaultdict(list)
            for (panel, k, i, p), g in groups.items():
                assert len(g) == 12
                delta = [g[b, ","] - g[b, ";"] for b in [1, 2, 4, 5, 7, 8]]
                panels[panel, k].append(
                    [np.log10(p), np.dot(delta, [-0.25, -0.25, 0.5, 0.5, -0.25, -0.25])]
                )
            for key, xy in panels.items():
                slopes[key].append(np.polyfit(*np.array(xy).T, 1)[0])
        for key, x in slopes.items():
            print(
                kind,
                size,
                key,
                "mean and paired seed t interval",
                ci(x),
                "slopes",
                np.round(x, 4),
            )
for size in ["300M", "1B"]:
    p = [
        r
        for r in read("training/pairs.csv")
        if r["size"] == size and r["label"] == "joined-spaced" and r["fmt"] == "eq"
    ]
    x = np.array([float(r["beta"]) for r in p])
    means = [abs(np.mean(x * s)) for s in itertools.product([-1, 1], repeat=len(x))]
    print(
        size,
        "paired beta",
        ci(x),
        "two-sided sign-flip tail under symmetry",
        np.mean(np.array(means) >= abs(x.mean()) - 1e-12),
    )
b = read("evidence/behavior.csv")
g = np.array(
    [
        [float(r[k + "_sp_acc"]) - float(r[k + "_join_acc"]) for k in ["max", "min"]]
        for r in b
    ]
)
print(
    "max/min average gains",
    g.mean(0),
    "both positive",
    sum((g > 0).all(1)),
    "opposite signs",
    sum(g.prod(1) < 0),
    "of",
    len(b),
)
for r, x in zip(b, g):
    print(r["model"], x.round(4))
import sys

sys.path.insert(0, str(Path.cwd()))
from src.acl_validation.training import match, profile

pairs = [
    r
    for r in read("training/pairs.csv")
    if r["size"] == "300M" and r["label"] == "joined-spaced" and r["fmt"] == "eq"
]
for restricted in [False, True]:
    qs = []
    reversals = 0
    for r in pairs:
        s = []
        for a, b in zip(profile(r["left"]), profile(r["right"]), strict=True):
            keep = match(a[1:3], b[1:3]) if restricted else True
            vals = []
            for _, n, g, v in (a, b):
                w = [(g == j) & keep for j in [1, 2, 7, 8]]
                x = [np.log10(n[i].astype(float)).mean() for i in w]
                m = [v[:, i, 0].mean(1) for i in w]

                def slope(i, j):
                    return (m[j] - m[i]) / (x[j] - x[i])

                assert np.all(np.abs(slope(0, 3)) > 1e-9)
                reversals += int(
                    np.sum(
                        (slope(0, 1) * slope(0, 3) < 0)
                        | (slope(2, 3) * slope(0, 3) < 0)
                    )
                )
                vals.append(np.mean((slope(2, 3) - slope(0, 1)) / slope(0, 3)))
            s.append(vals)
        x, y = np.median(s, axis=0)
        qs.append(x - y)
    print(
        "Outer Q restricted",
        restricted,
        ci(qs),
        np.round(qs, 4),
        "reversed local slopes (layer panels)",
        reversals,
    )
for scope in ["arm", "mix"]:
    e = {
        (r["arm"], r["seed"]): float(r["numbers"])
        for r in read("training/exposure.csv")
        if r["stage"] == "e18" and r["scope"] == scope
    }
    x = np.array(
        [
            (e["code_commajoin", r["seed"]] - e["code_commasp", r["seed"]]) / 1000
            for r in pairs
        ]
    )
    y = np.array([float(r["beta"]) for r in pairs])
    print("Exposure", scope, x, "change in thousands")
    if scope == "arm":
        print(
            "tipping slope",
            y.sum() / x.sum(),
            "leave-one-out",
            (y.sum() - y) / (x.sum() - x),
        )
for r in read("evidence/behavior.csv"):
    if "OLMo-2-1124-7B" in r["model"]:

        def bounds(fmt):
            x, y = [float(r[k + "_" + fmt + "_acc"]) for k in ["max", "min"]]
            return max(0, x + y - 1), min(x, y)

        l, u = bounds("sp")
        p, q = bounds("join")
        print("OLMo 7B joint change bounds", l - q, u - p)
from scipy.stats import spearmanr

print(
    "Exposure vs beta",
    spearmanr(
        [974, 941, 1018, 786, 1512],
        [float(r["beta"]) for r in sorted(pairs, key=lambda row: int(row["seed"]))],
    ),
)
b = read("evidence/behavior.csv")
g = np.array(
    [
        [
            float(r[k + "_sp_margin"]) - float(r[k + "_join_margin"])
            for k in ["max", "min"]
        ]
        for r in b
    ]
)
print("margin gains", g.mean(0), "opposite signs", sum(g.prod(1) < 0))
for size in ("300M", "1B"):
    z = np.load(R / f"runpod/frozen/scores_{size}.npz", allow_pickle=False)
    ds = []
    for seed in range(8101, 8106):
        v = [
            z[f"{arm}_{seed}"].mean(0)[600:].reshape(50, 2, 6, 4, 2)[:, 1]
            for arm in ["no_code", "code"]
        ]
        u = v[0] - v[1]
        d = (u[..., 0] - u[..., 1]).mean(0)
        e = (d[:, 1] - d[:, 2]).reshape(3, 2)
        ds.append(e[:, 0] - e[:, 1])
    ds = np.array(ds)
    print("Within width low minus high:", size, ci(ds[:, 1]), ci(ds @ [-0.5, 1, -0.5]))
probes = {
    (r["model"], r["train"], r["test"]): float(r["beta"])
    for r in read("training/probe.csv")
}
for m in sorted({k[0] for k in probes}):
    print(
        "Decoder",
        m,
        [
            round(probes[m, d, "eqcsp"] - probes[m, d, "eq"], 5)
            for d in ["prose", "mix", "same"]
        ],
    )
for r in b:
    if "OLMo-2-1124-7B" in r["model"]:
        limits = []
        for f in ["sp", "join"]:
            bounds = []
            for sub in ["same", "diff"]:
                x, y = [
                    float(r[k + "_" + f + "_acc_" + sub + "_digits"])
                    for k in ["max", "min"]
                ]
                bounds.append([max(0, x + y - 1), min(x, y)])
            w = float(r["n_same"]) / float(r["n"])
            limits.append(np.array([w, 1 - w]) @ bounds)
        print("Stratified joint bounds", limits[0] - limits[1][::-1])
