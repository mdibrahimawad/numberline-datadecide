"""Offline historical audit. Run from checkout with OPENBLAS_NUM_THREADS=1 python next/history/recheck.py."""

import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest, t

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
TABLE = ROOT / "results/acl_validation/training"
BANDS = (1, 2, 4, 5, 7, 8)


def read_csv(name):
    with (TABLE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def originals(seed):
    """Independent reconstruction for joined eq only. RNG consumes the four excluded bands too."""
    rng = random.Random(seed)
    out = []
    for group in range(10):
        c = 10 ** (1 + group / 3)
        for _ in range(100):
            target = rng.randint(math.ceil(0.9 * c), math.floor(1.1 * c))
            context = [rng.randint(0, 10000) for _ in range(3)]
            out.append((",".join(f"{n}={n}" for n in context) + f",{target}=", target))
    return out


def certified(initial, final, stats, *, bounds=False):
    """Conservative mask of first-draw successes. Retry collisions are never assumed impossible."""
    n = len(initial)
    assert stats["accepted"] == n and stats["failed_slots"] == 0
    rejected = stats["tried"] - n
    examples = [r["prompt"] for r in stats["examples"]]
    assert len(examples) == min(rejected, 3)
    slots = {p: i for i, (p, _) in enumerate(initial)}
    assert len(slots) == n
    changed = {i for i, (_, v) in enumerate(initial) if v != final[i]}
    assert len(changed) <= rejected
    ids = [slots.get(p, -1) for p in examples]
    # At least len(changed) first draws failed. The first such failures were logged in slot order.
    first = min(len(changed), len(ids))
    known = ids[:first]
    assert all(i >= 0 for i in known) and sorted(set(known)) == known
    failed = changed.union(known)
    if rejected:
        assert ids[0] >= 0
        failed.add(ids[0])
    assert len(failed) <= rejected

    def result(mask):
        possible = np.array([i not in failed for i in range(n)])
        assert np.all(~mask | possible)
        return (mask, possible) if bounds else mask

    if len(failed) == rejected:
        # No more failures possible.
        return result(np.array([i not in failed for i in range(n)]))
    # If first-pass rejections exceed log capacity they start with all three examples.
    # Otherwise every initial failure is already in the log, even if a retry matches an initial prompt.
    more_possible = rejected > 3 and ids[0] >= 0 and ids == sorted(set(ids))
    last = ids[-1] if more_possible else n
    return result(
        np.array([i < last and i not in ids and i not in changed for i in range(n)])
    )


def beta(target, scores):
    """Profiled squared error with explicit intercept, independent grid + local refinement."""
    x = np.log10(target.astype(float)) - 1
    y = scores - np.mean(scores)
    assert y @ y > 0 and np.ptp(x) > 0

    def loss(logb):
        z = np.expm1(x * logb) / logb if logb else x.copy()
        z -= z.mean()
        return -(float(z @ y) ** 2) / float(z @ z)

    grid = np.linspace(-6.0, 6.0, 121)
    z = np.expm1(np.outer(grid, x))
    z[60] = x
    z -= z.mean(1, keepdims=True)
    gains = (z @ y) ** 2 / (z * z).sum(1)
    j = int(gains.argmax())
    fit = minimize_scalar(
        loss,
        bounds=(grid[max(0, j - 1)], grid[min(120, j + 1)]),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert fit.success and np.isfinite(fit.fun)
    return math.exp(fit.x)


def measure(arrays, masks=None):
    out = []
    for seed, (target, group, scores) in arrays.items():
        keep = np.isin(group, BANDS) if masks is None else masks[seed]
        if not all(np.any(keep & (group == b)) for b in BANDS):
            return None
        outer = keep & ~np.isin(group, (4, 5))
        rows = []
        for y in scores:
            m = [np.mean(y[(group == b) & keep]) for b in BANDS]
            assert abs(m[-1] - m[0]) > 1e-8
            p3 = ((m[2] + m[3]) / 2 - m[0]) / (m[-1] - m[0])
            rows.append(
                [beta(target[keep], y[keep]), p3, beta(target[outer], y[outer])]
            )
        out.append(np.mean(rows, axis=0))
    return np.median(out, axis=0)


def load(path):
    arrays = {}
    with np.load(ROOT / path, allow_pickle=False) as raw:
        for seed in (45, 46, 47):
            n, g, scores = [
                raw[f"seed{seed}_" + k] for k in ("targets", "groups", "pc_scores")
            ]
            assert scores.shape == (17, len(n), 5) and np.isfinite(scores).all()
            assert len(g) == len(n) and np.all(n > 0)
            arrays[seed] = (n, g, scores[5:12, :, 0].astype(float))
    return arrays


def paired_masks(left, right, la, ra, key, coverage):
    stats = [
        json.loads((ROOT / p).with_suffix(".json").read_text())["filter"]
        for p in (left, right)
    ]
    masks = {}
    for seed in la:
        drawn = originals(seed)
        masks[seed] = np.zeros(1000, bool)
        for b in BANDS:
            sl = slice(100 * b, 100 * b + 100)
            both = []
            for arm, meta in zip((la, ra), stats, strict=True):
                n, g, _ = arm[seed]
                np.testing.assert_array_equal(g, np.repeat(np.arange(10), 100))
                both.append(
                    certified(drawn[sl], n[sl], meta[str(seed)][str(b)], bounds=True)
                )
            (left_ok, left_possible), (right_ok, right_possible) = both
            matched = left_ok & right_ok
            possible = left_possible & right_possible
            masks[seed][sl] = matched
            for arm in (la, ra):
                np.testing.assert_array_equal(
                    arm[seed][0][sl][matched],
                    np.array([v for p, v in drawn[sl]])[matched],
                )
            coverage.append(
                dict(
                    **key,
                    prompt=seed,
                    band=b,
                    left=int(sum(left_ok)),
                    right=int(sum(right_ok)),
                    common=int(sum(matched)),
                    upper=int(sum(possible)),
                    same_final_value=int(sum(la[seed][0][sl] == ra[seed][0][sl])),
                    common_bitmap="".join(map(str, matched.astype(int))),
                )
            )
    return masks


def summarize(x):
    x = np.asarray(x)
    n = len(x)
    half = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    loo = (x.sum() - x) / (n - 1)
    return dict(
        n=n,
        mean=x.mean(),
        lo=x.mean() - half,
        hi=x.mean() + half,
        loo_min=min(loo),
        loo_max=max(loo),
        positive=int(sum(x > 0)),
        negative=int(sum(x < 0)),
        exact_two_sided_sign=binomtest(int(sum(x > 0)), int(sum(x != 0))).pvalue
        if np.any(x)
        else 1.0,
    )


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    hashes = read_csv("inputs")
    for row in hashes:
        assert (
            hashlib.sha256((ROOT / row["path"]).read_bytes()).hexdigest()
            == row["sha256"]
        ), row["path"]
    original, cache, checks, coverage, paired, comparison = {}, {}, [], [], [], []
    labels = ["beta", "p3", "beta_no3"]
    for row in read_csv("pairs"):
        for path in (row["left"], row["right"]):
            if path not in original:
                cache[path] = load(path)
                original[path] = measure(cache[path])
        left, right = row["left"], row["right"]
        diff = original[left] - original[right]
        err = abs(diff - [float(row[k]) for k in labels])
        assert max(err) < 2e-5, (left, right, err)
        key = {k: row[k] for k in ("label", "size", "fmt", "seed")}
        checks.append(dict(**key, **dict(zip(labels, diff)), max_abs_error=max(err)))
        if key["label"] not in ("joined-spaced", "joined-semi"):
            continue
        masks = paired_masks(left, right, cache[left], cache[right], key, coverage)
        l, r = [measure(cache[p], masks) for p in (left, right)]
        for mode, delta in [
            ("all_filtered", diff),
            ("certified_first", None if l is None else l - r),
        ]:
            paired.append(
                dict(
                    **key,
                    mode=mode,
                    **dict(zip(labels, [None] * 3 if delta is None else delta)),
                )
            )
    write("reconstruction", checks)
    write("common_slots", coverage)
    write("paired", paired)
    for label, size, mode in sorted(
        set((r["label"], r["size"], r["mode"]) for r in paired)
    ):
        group = [
            r
            for r in paired
            if (r["label"], r["size"], r["mode"]) == (label, size, mode)
        ]
        for k in labels:
            if all(r[k] is not None for r in group):
                comparison.append(
                    dict(
                        label=label,
                        size=size,
                        mode=mode,
                        metric=k,
                        **summarize([r[k] for r in group]),
                    )
                )
    write("intervals", comparison)
    print(
        f"Validated {len(hashes)} inputs and {len(checks)} paired rows. Max discrepancy {max(x['max_abs_error'] for x in checks):.8g}"
    )
    exposure = []
    for seed in range(5):
        arms = [
            json.loads(
                (ROOT / f"results/e18/b/data_code_{name}_s{seed}.json").read_text()
            )
            for name in ("commajoin", "commasp", "semijoin")
        ]
        for sample in ("alpha_arm", "alpha_mix"):
            for comparator, right in zip(("spaced", "semi"), arms[1:], strict=True):
                a, b = arms[0][sample], right[sample]
                assert a["tokens_counted"] == b["tokens_counted"] == 30_000_000
                exposure.append(
                    dict(
                        seed=seed,
                        scope=sample,
                        comparator=comparator,
                        tokens=a["tokens_counted"],
                        joined_count=int(a["numbers"]),
                        comparison_count=int(b["numbers"]),
                        difference=int(a["numbers"] - b["numbers"]),
                        relative=(a["numbers"] / b["numbers"] - 1),
                        delta_ols=a["alpha_ols"] - b["alpha_ols"],
                        delta_mle=a["alpha_mle"] - b["alpha_mle"],
                    )
                )
    write("exposure", exposure)


if __name__ == "__main__":
    main()
