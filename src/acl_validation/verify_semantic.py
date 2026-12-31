"""Verify archived log probabilities and reproduce the frozen semantic decisions offline."""
import gzip
import json
from pathlib import Path

import numpy as np

from src.acl_validation import semantic as s

ROOT = Path("results/acl_validation/semantic")


def compare(actual, expected, key=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            compare(actual[name], value, name)
    elif isinstance(expected, (list, float)):
        # Float32 exp/reductions can differ by one unit in the last place.
        atol = 1e-7 if key == "mean_answer_mass" else 1e-12
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    else:
        assert actual == expected


def verify(root=ROOT):
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    raw = gzip.decompress((root / "inputs.jsonl.gz").read_bytes())
    report = json.loads((root / "semantic.json").read_text())
    assert s.fingerprint(raw) == s.DIGEST == report["digest"]
    assert report["revisions"] == s.REVISIONS
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == len({r["prompt"] for r in rows}) == 10240
    for r, p in zip(rows, s.prompts(), strict=True):
        assert all(r[k] == v for k, v in p.items())
        assert r["labels"] == [6279, 1621]
    for i in range(0, len(rows), 5):
        a, b, c = [r["ids"] for r in rows[i:i+3]]
        assert len(a) == len(b) == len(c)
        start = max(j for j in range(len(a)-1) if a[j:j+2] == [187, 187]) + 2
        colon = a.index(27, start)
        assert a[:start] == b[:start] == c[:start]
        assert a[colon:] == b[colon:] == c[colon:]

    # Independent arithmetic labels and switch assignment without the tensor layout.
    cases = rows[::5]
    single = np.array([1000*r["x"] + r["y"] > r["threshold"] for r in cases])
    pair = np.array([r["y"] > r["threshold"] for r in cases])
    direction = np.array([1 - 2*r["reverse"] for r in cases])
    switch = single != pair
    width = np.array([r["width"] for r in cases])
    main = np.array([r["template"] < 2 for r in cases])
    for size, arms in s.REVISIONS.items():
        results = {}
        for arm in arms:
            key = size + "_" + arm
            path = root / f"scores_{key}.npy"
            ref = report["checkpoints"][key]
            assert s.fingerprint(path.read_bytes()) == ref["sha256"]
            a = np.load(path, allow_pickle=False)
            assert a.shape == (10240, 2) and a.dtype == np.float32
            assert np.isfinite(a).all() and a.max() <= 0
            assert np.logaddexp(*a.astype(float).T).max() <= 1e-6
            compare(dict(s.report(a), sha256=ref["sha256"]), ref)
            results[arm] = s.effects(a)
            z = (a[:, 0] - a[:, 1]).astype(float).reshape(-1, 5) * direction[:, None]
            for name, mask in [("main", main), ("replication", ~main)]:
                panel = ref["panels"][name]
                for label, cell, truth, subset in [
                    ("plain", 3, single, width == 4), ("delimited", 4, pair, width == 3),
                    ("joined_single", 0, single, width == 4), ("joined_pair", 1, pair, width == 3),
                    ("stable_single", 0, single, ~switch), ("stable_pair", 1, pair, ~switch),
                ]:
                    correct = z[:, cell] * np.where(truth, 1, -1) > 0
                    assert correct[mask & subset].mean() == panel["checks"][label]
                gap = z[:, 0] - z[:, 1]
                adjusted = gap[mask & switch].mean() - gap[mask & ~switch].mean()
                compare(adjusted, panel["cue_adjusted"])
                both = (z[:, 0] > 0) & (z[:, 1] < 0)
                assert both[mask & switch].mean() == panel["switch_both_correct"]
        x, y = results["no_code"], results["code"]
        compare(dict(no_code_minus_code_neutral_rate=s.interval((x[4]-y[4])/2),
                     no_code_minus_code_adjusted=s.interval(x[3]-y[3])), report["contrasts"][size])
    return report["checkpoints"]


if __name__ == "__main__":
    for model, r in verify().items():
        print(model, "controls", r["controls_pass"], "passes", r["passes"], r["adjusted_ci"])
