"""Recheck model eligibility, aggregation and exact tests, then E19 candidate overlap."""

import csv
import itertools
import json
import random
from pathlib import Path

import numpy as np

from next.worker import tokenizer


def original():
    folder = Path("aaai_stage/results_aaai/data")

    def rows(name):
        with (folder / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    keep = []
    for r in rows("alpha_beta_model_selection"):
        a, b, c, d = map(
            float,
            [
                r[k]
                for k in [
                    "numeric_min_rho",
                    "numeric_min_ev",
                    "max_control_rho",
                    "median_r2_beta",
                ]
            ],
        )
        include = (
            a >= 0.85
            and b >= 0.30
            and a - c >= 0.10
            and d >= 0.2
            and r["training_stage_pass"] == "True"
        )
        assert include == (r["included"] == "True")
        if include:
            keep.append(r["model"])
    assert len(keep) == 10
    panel = rows("alpha_beta_filtered_corpus_estimators")
    assert len(panel) == 6
    out = {}
    for method in ["expo", "log"]:
        key = f"beta_{method}_mean"
        pts = []
        for r in panel:
            src = [
                m
                for m in rows("alpha_beta_all_models_estimators")
                if m["model"] in keep and m["corpus"] == r["corpus"]
            ]
            assert len(src) == int(r["models"])
            beta = np.mean([float(m[key]) for m in src])
            np.testing.assert_allclose(beta, float(r[key]), atol=1e-9)
            pts.append((float(r["alpha"]), beta))
        x, y = np.array(pts).T

        def corr(x, y):
            return np.corrcoef(x, y)[0, 1]

        observed = corr(x, y)
        out[method] = dict(
            r=observed,
            p=sum(
                abs(corr(x, v)) >= abs(observed) - 1e-12
                for v in itertools.permutations(y)
            )
            / 720,
            delete_one={
                row["corpus"]: corr(np.delete(x, i), np.delete(y, i))
                for i, row in enumerate(panel)
            },
        )
    return out


def overlap():
    rng = random.Random(0)
    pairs = []
    while len(pairs) < 600:
        a, b = [rng.randint(1, 10 ** rng.randint(1, 4) - 1) for _ in range(2)]
        if a != b:
            pairs.append((a, b))
    tok = tokenizer()
    out = dict(
        first_larger=sum(a > b for a, b in pairs),
        unique=len(set(pairs)),
        equal_length=sum(len(str(a)) == len(str(b)) for a, b in pairs),
    )
    for name, space in [("code_form", ""), ("prose", " ")]:

        def ids(x):
            return tok.encode(space + str(x), add_special_tokens=False).ids

        out[name] = [
            (i, a, b)
            for i, (a, b) in enumerate(pairs)
            if ids(max(a, b))[: len(ids(min(a, b)))] == ids(min(a, b))
        ]
    return out


if __name__ == "__main__":
    print(json.dumps(dict(aaai=original(), e19=overlap()), indent=2))
