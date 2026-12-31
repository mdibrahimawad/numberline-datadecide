import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

root = Path("results/acl_validation/runpod")


def read(p):
    return json.loads(p.read_bytes())


def sha(x):
    return hashlib.sha256(x).hexdigest()


def test(x, y):
    np.testing.assert_allclose(x, y, atol=2e-9, rtol=1e-7)


def ci(v):
    m = np.mean(v)
    h = t.ppf(0.975, 4) * np.std(v, ddof=1) / np.sqrt(5)
    return np.round([m, m - h, m + h], 6)


def calibrate(x, y, ref=None):
    slope, bias = np.polyfit(y, x, 1)
    d = dict(
        slope=slope,
        bias=(x - y).mean(),
        corr_squared=np.corrcoef(x, y)[0, 1] ** 2,
        rmse=np.mean((x - y) ** 2) ** 0.5,
        r_squared=1 - np.sum((x - y) ** 2) / np.sum((y - y.mean()) ** 2),
    )
    if ref:
        for k in d:
            test(d[k], ref[k])
    return list(d.values())


def verify():
    for main in [True, False]:
        folder = root / ("frozen" if main else "review_controls")
        meta = read(folder / ("manifest.json" if main else "control.json"))
        raw = gzip.decompress(
            (folder / ("inputs.jsonl.gz" if main else "design.gz")).read_bytes()
        )
        assert sha(raw) == meta["inputs_sha256" if main else "digest"]
        records = list(map(json.loads, raw.splitlines())) if main else json.loads(raw)
        ys = np.log10([r["n"] for r in records]).reshape(5, -1)[:, 600:]
        for size in ["300M", "1B"]:
            j = read(folder / (("full_" if main else "public_") + size + ".json"))
            path = folder / (("scores_" if main else "public_") + size + ".npz")
            assert (
                (j["scores_sha256"] == sha(path.read_bytes()) and j["sha256"] == sha(raw))
                if main
                else j["digest"] == sha(raw)
            )
            z = np.load(path, allow_pickle=False)
            print(size, "main" if main else "extra", sha(path.read_bytes()))
            arms = []
            scaled = []
            for arm in ["no_code", "code"]:
                scores = []
                slopes = []
                cal = []
                lengths = []
                for i, seed in enumerate(meta["seeds"]):
                    a = z[f"{arm}_{seed}"]
                    assert a.shape == (7, len(ys[i])) and np.isfinite(a).all()
                    r = (j["arms"] if main else j)[arm][i]
                    pred = a.mean(0)
                    calibrate(pred[:600], ys[i, :600], r["validation"])
                    shape = (-1, 2, 3, 2, 4 if main else 2, 2)
                    x = pred[600:].reshape(shape)
                    y = ys[i, 600:].reshape(shape)
                    sel = np.s_[:, 1] if main else np.s_[:]
                    cal.append(
                        calibrate(
                            x[sel].flatten(),
                            y[sel].flatten(),
                            (r["matched"] if main else r)["transfer"],
                        )
                    )
                    slopes.append(cal[-1][0])
                    lengths.append(
                        [
                            calibrate(
                                x[:, int(main), l].flatten(),
                                y[:, int(main), l].flatten(),
                                r["matched"]["by_length"][l] if main else None,
                            )[-1]
                            for l in range(3)
                        ]
                    )
                    delta = (x[..., 0] - x[..., 1]).mean(axis=(0, 3))
                    weighted = delta * np.array([-0.5, 1, -0.5])[None, :, None]
                    jumps = weighted[:, :, :-1] - weighted[:, :, 1:]
                    if main:
                        for k, panel in enumerate(["ordinary", "matched"]):
                            test(weighted[k].sum(0), r[panel]["D"])
                            test(jumps[k].sum(0), r[panel]["J"])
                        scores.append(jumps.sum(1))
                    else:
                        test(jumps[:, :, 0], r["contributions"])
                        scores.append(jumps[:, :, 0])
                print(
                    arm,
                    "slope bias corr2 RMSE R2",
                    np.round(np.mean(cal, 0), 4),
                    "length R2",
                    np.round(np.mean(lengths, 0), 3),
                )
                arms.append(np.array(scores))
                scaled.append(arms[-1] / np.array(slopes)[:, None, None])
            diff = arms[0] - arms[1]
            sd = scaled[0] - scaled[1]
            if main:
                for k, panel in enumerate(["ordinary", "matched"]):
                    d = diff[:, k]
                    b = d @ [-0.5, 1, -0.5]
                    c = j["contrasts"][panel]
                    test(b, c["B_difference"]["seeds"])
                    test(d[:, 1], c["T"]["seeds"])
                    print(
                        panel,
                        "flanks + center",
                        d.mean(0),
                        "B",
                        ci(b),
                        "T",
                        ci(d[:, 1]),
                        "rescaled B",
                        ci(sd[:, k] @ [-0.5, 1, -0.5]),
                    )
            else:
                for k, panel in enumerate(["equal", "split"]):
                    test(diff[:, k].sum(1), j[panel]["seeds"])
                    print(
                        panel,
                        diff[:, k].mean(0),
                        "T",
                        ci(diff[:, k].sum(1)),
                        "rescaled T",
                        ci(sd[:, k].sum(1)),
                    )
    with open(root / "frozen/prefix_sensitivity.csv") as f:
        rows = list(csv.DictReader(f))
    for size in ["300M", "1B"]:
        print(
            size,
            "ordinary equal subset",
            ci(
                [
                    float(r["difference"])
                    for r in rows
                    if r["size"] == size and r["subset"] == "equal"
                ]
            ),
        )


if __name__ == "__main__":
    verify()
