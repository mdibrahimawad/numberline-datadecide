import collections
import csv

import numpy as np
from scipy.stats import t


def read(x):
    return list(csv.DictReader(open("results/acl_validation/" + x + ".csv")))


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


e = read("evidence/recipes")


def v(k):
    return np.array([float(r[k]) for r in e])


a, z = v("alpha_ols"), v("starcoder")


def res(x):
    return x - np.polyval(np.polyfit(z, x, 1), z)


for key in ["spaced", "joined", "prose"]:
    y = v(key)
    print(
        key,
        "OLS, MLE, share, partial",
        np.round(
            [corr(a, y), corr(v("alpha_mle"), y), corr(z, y), corr(res(a), res(y))], 5
        ),
    )
groups = collections.defaultdict(list)
for r in read("geometry/cross_family"):
    if r["included"] == "True":
        groups[r["dataset"]].append([float(r[k]) for k in ["alpha", "beta"]])
print(
    "Retained models and corpora",
    sum(map(len, groups.values())),
    len(groups),
    corr(*np.array([np.mean(g, 0) for g in groups.values()]).T),
)
for mode, mincount in [("filtered", 1), ("filtered", 100), ("unfiltered", 1)]:
    p = [
        r
        for r in read("geometry/pairs")
        if r["mode"] == mode and int(r["min_count"]) >= mincount
    ]
    print(
        mode,
        mincount,
        "pairs, beta positive, P3 negative",
        len(p),
        sum(float(r["beta"]) > 0 for r in p),
        sum(float(r["p3"]) < 0 for r in p),
    )
for label, size in [
    ("joined-spaced", "300M"),
    ("joined-spaced", "1B"),
    ("joined-semi", "300M"),
]:
    p = [
        r
        for r in read("training/pairs")
        if r["label"] == label and r["size"] == size and r["fmt"] == "eq"
    ]
    for k in ["beta", "p3", "beta_no3"]:
        x = np.array([float(r[k]) for r in p])
        n = len(p)
        print(
            label,
            size,
            k,
            "pairs",
            x.round(5),
            "mean, interval",
            np.round(
                [
                    x.mean(),
                    *t.interval(
                        0.95, n - 1, loc=x.mean(), scale=x.std(ddof=1) / np.sqrt(n)
                    ),
                ],
                5,
            ),
        )
