"""Paired analyses of archived continuation experiments. Run from the project root."""
import csv
import json
from hashlib import sha256
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from src.acl_validation.geometry import G as GROUPS, OUTER, curve, fit, measure, position

ROOT = Path("results")
OUT = ROOT / "acl_validation/training"
J, S, H, C = "code_commajoin", "code_commasp", "code_semijoin", "control"


def read(path):
    return json.loads(path.read_text())


def summarize(values):
    """Unit is a paired training seed. t limits are descriptive at small n."""
    x = np.asarray(values, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Incomplete contrast")
    width = student.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    loo = (x.sum() - x) / (len(x)-1)
    return dict(n=len(x), positive=int(sum(x > 0)), negative=int(sum(x < 0)),
                mean=x.mean(), lo=x.mean()-width, hi=x.mean()+width,
                loo_min=loo.min(), loo_max=loo.max())


def match(a, b):
    t, g = a
    u, h = b
    if not np.array_equal(g, h) or len(t) != len(u):
        raise ValueError("Mismatched slots")
    keep = (t == u) & np.isin(g, GROUPS)
    if set(g[keep]) != set(GROUPS):
        raise ValueError("Missing matched band")
    return keep


def profile(path):
    with np.load(path, allow_pickle=False) as z:
        for seed in range(45, 48):
            t, g, v = (z[f"seed{seed}_{k}"] for k in ("targets", "groups", "pc_scores"))
            if v.shape != (17, len(g), 5) or len(t) != len(g):
                raise ValueError(path)
            yield seed, t, g, v[5:12].astype(float)


def sensitivity(left, right, key, tables):
    """Reuse archived PCs. Equal targets in the same slot can have different contexts."""
    paired = []
    for a, b in zip(profile(left), profile(right), strict=True):
        seed, t, g, _ = a
        keep = match(a[1:3], b[1:3])
        meta = dict(**key, prompt_seed=seed)
        for group in GROUPS:
            tables["slots"].append(dict(**meta, group=group, retained=sum(keep & (g == group)),
                                        total=sum(g == group)))
        arms = []
        for _, _, _, scores in (a, b):
            layers = []
            for y in scores[:, :, 0]:
                m = np.array([y[keep & (g == i)].mean() for i in GROUPS])
                beta = fit(np.log10(t[keep])-1, y[keep])["beta"]
                layers.append([beta, (m[2:4].mean()-m[0])/(m[-1]-m[0])])
            arms.append(np.mean(layers, axis=0))
        paired.append(arms)
    x, y = np.median(paired, axis=0)
    return dict(zip(("slot_beta", "slot_p3"), x-y))


def omit_outer(path):
    """Drop a band from the calibration fit only. PC1 and evaluation targets stay fixed."""
    rows = []
    hits = np.zeros(len(OUTER), int)
    for _, t, g, scores in profile(path):
        x = np.log10(t.astype(float))-1
        masks = [g == i for i in GROUPS]
        grid = []
        for y in scores[:, :, 0]:
            obs = position(np.array([y[m].mean() for m in masks]))
            residuals = []
            for j, omit in enumerate(OUTER):
                use = np.isin(g, OUTER) & (g != omit)
                f = fit(x[use], y[use])
                if not f["converged"]:
                    raise ValueError(path)
                hits[j] += f["bound_distance"] < .01
                pred = curve(x, f["log_beta"])
                residuals.append(obs-position(np.array([pred[m].mean() for m in masks])))
            grid.append(residuals)
        rows.append(np.mean(grid, axis=0))
    return np.median(rows, axis=0), hits


def decision20(joined, semi):
    j, h = np.mean(joined), np.mean(semi)
    if j < .03:
        return "failed replication"
    comma = h <= .04 and sum(np.asarray(semi) < joined) >= 2
    general = h >= .03 and h >= j/2
    if comma == general:
        return "inconclusive"
    return "comma" if comma else "format exposure"


def decision21(shuffle, resample):
    s, r = np.mean(shuffle), np.mean(resample)
    if r < .1:
        return "no conclusion"
    if s <= r/2 and np.all(np.asarray(shuffle) < resample):
        return "supported"
    return "not supported" if s >= .75*r else "inconclusive"


def archive(tables):
    for stage in ("e18", "e20", "e21"):
        base = ROOT / stage / "b"
        for path in sorted(base.glob("*/summary.json")):
            data = read(path)
            for tag, row in data["evals"].items():
                if row["tokens"] != row["step"]*data["tokens_per_step"]:
                    raise ValueError(path)
                tables["trajectory"].append(dict(stage=stage, run=path.parent.name,
                    tag=tag, lr=data["lr"], **row))
        for path in sorted(base.glob("data_*.json")):
            d = read(path)
            ref = read(base / f"data_control_s{d['seed']}.json") if stage != "e21" else read(
                ROOT / f"e18/b/data_control_s{d['seed']}.json")
            for scope in ("arm", "mix"):
                a = d["alpha_"+scope]
                tables["exposure"].append(dict(stage=stage, arm=d["arm"], seed=d["seed"],
                    scope=scope, alpha=a["alpha_ols"], numbers=a["numbers"], tokens=a["tokens_counted"],
                    delta=a["alpha_ols"]-ref["alpha_"+scope]["alpha_ols"],
                    glued_per_1k=d.get("layout_"+scope, {}).get("per_1k_glued_left")))


def run():
    tables = defaultdict(list)
    archive(tables)
    cache = {}

    def endpoint(stage, arm, seed, size="300M", fmt="eq"):
        suffix = "_1B" if size == "1B" else ""
        folder = ROOT / f"{stage}/b/{arm}_s{seed}{suffix}"
        file = folder / f"{fmt}_t100.npz"
        if file in cache:
            return cache[file]
        meta = dict(stage=stage, size=size, arm=arm, seed=seed, fmt=fmt)
        summary = read(folder/"summary.json")
        start, end = [summary["evals"][k] for k in ("t000", "t100")]
        if (summary["seed"], summary["arm"], summary["lr"], end["tokens"]) != (seed, arm, .0003, 299892736):
            raise ValueError(folder)
        layers = []
        row = measure(file, layers=layers, verify=True)
        if abs(row["beta"]-end[fmt]) > 1e-5 or not np.isfinite(row["beta"]):
            raise ValueError(f"Saved beta mismatch {file}")
        tables["endpoints"].append(dict(**meta, start=start[fmt], **row))
        for v in layers:
            v["prompt_seed"] = v.pop("seed")
            tables["layers"].append({**meta, **v})
        if row["failed"] or row["failed_no3"] or max(v["log_error"] for v in layers) > 1e-4:
            raise ValueError(f"Fit verification failed {file}")
        stats = read(file.with_suffix(".json"))["filter"]
        for p, t, g, _ in profile(file):
            for i in GROUPS:
                f = stats[str(p)][str(i)]
                if f["accepted"] != sum(g == i) or f["accepted"] > f["tried"]:
                    raise ValueError(file)
                tables["acceptance"].append(dict(**meta, prompt_seed=p, group=i,
                    accepted=f["accepted"], tried=f["tried"], unique=len(np.unique(t[g == i]))))
        cache[file] = row, start[fmt], file
        return cache[file]

    def contrast(label, left, right, n, size="300M", fmt="eq", stage="e18", slots=False):
        values = []
        for seed in range(n):
            def fetch(arm):
                source = stage
                if stage == "e21" and (arm == C or (arm == "code_resample" and seed < 2)):
                    source = "e18"
                return endpoint(source, arm, seed, size, fmt)
            (x, a, p), (y, b, q) = fetch(left), fetch(right)
            if abs(a-b) > 1e-6:
                raise ValueError(f"Baseline mismatch {p} vs {q}")
            key = dict(label=label, size=size, fmt=fmt, seed=seed)
            v = {k: x[k]-y[k] for k in ("beta","p3","beta_no3","excess","beta_median","beta_geometric",
                        "pc5", "pc5_centered", "pc5_ratio", "p3_centered")}
            if slots:
                v.update(sensitivity(p, q, key, tables))
                lx, lb = omit_outer(p)
                rx, rb = omit_outer(q)
                for band, delta, hits in zip(OUTER, lx-rx, lb+rb):
                    tables["leave_band"].append(dict(**key, omitted=band, excess_delta=delta,
                                                     boundary_fits=hits))
            tables["pairs"].append(dict(**key, left=str(p), right=str(q), baseline=a-b, **v))
            values.append(v)
        return {k: np.array([v[k] for v in values]) for k in values[0]}

    for size, n in (("300M", 5), ("1B", 3)):
        contrast("joined-spaced", J, S, n, size, slots=True)
        contrast("joined-control", J, C, n, size)
        contrast("spaced-control", S, C, n, size)
    contrast("joined-semi", J, H, 5, slots=True)
    for arm in ("code", "code_resample", "text_codemix", "code_join25", "code_join50", "code_join75"):
        contrast(arm+"-control", arm, C, 3 if arm == "code" else 2)
    effects = {}
    for arm in (J, H):
        for fmt in ("eq","eqsemi","eqcsp","prose"):
            effects[arm, fmt] = contrast("e20_"+arm+"-control", arm, C, 3, fmt=fmt, stage="e20")
    j, h = effects[J,"eq"]["beta"], effects[H,"eqsemi"]["beta"]
    for i in range(3):
        row = {}
        for k in ("beta","p3"):
            row[k] = ((effects[J,"eq"][k]-effects[H,"eq"][k]) -
                      (effects[J,"eqsemi"][k]-effects[H,"eqsemi"][k]))[i]
        for arm in (C,J,H):
            row[arm+"_test_gap"] = (endpoint("e20",arm,i,fmt="eqcsp")[0]["beta"] -
                                    endpoint("e20",arm,i)[0]["beta"])
        tables["interaction"].append(dict(seed=i, **row))
    s, r = [contrast("e21_"+arm+"-control", arm, C, 3, stage="e21")["beta_no3"]
            for arm in ("code_shuffle","code_resample")]
    tables["rules"].append(dict(J=j.mean(), S_semi=h.mean(),
        decision20=decision20(j,h),
        S_shuffle=s.mean(), R=r.mean(), predictability=decision21(s,r)))
    for seed in range(3):
        leak = read(ROOT/"e19"/("leak_spacing.json" if seed < 2 else "leak_s2.json"))
        a,b = [leak[f"ckpt:{arm}_s{seed}"] for arm in (J,S)]
        tables["unfiltered"].append(dict(seed=seed,
            **{k:a[k]["beta"]-b[k]["beta"] for k in ("eq","eqsemi","eqlastsp","prose")},
            fixed=a["fixeddir_eq_from_prose"]["beta_fixed"]-b["fixeddir_eq_from_prose"]["beta_fixed"]))
    for name, d in read(ROOT/"e19/patch_dd.json").items():
        b = d["beta"]
        for label, v in b.items():
            tables["patch"].append(dict(model=name, late_layer=d["late_layer"], patch=label,
                beta=v, base=b["none"], donor=b["donor"], delta=v-b["none"]))
    for file in ("nexttok","nexttok_ckpt"):
        for model, formats in read(ROOT/f"e20/{file}.json").items():
            for fmt, lengths in formats.items():
                for length, v in lengths.items():
                    tables["next_token"].append(dict(model=model, fmt=fmt, length=length, **v))
    for file in ("probe","probe_ckpt"):
        for model, values in read(ROOT/f"e20/{file}.json").items():
            for direction, v in values.items():
                train, test = direction.split("->")
                tables["probe"].append(dict(model=model, train=train, test=test, beta=v["beta"],
                    **{f"m{i}": m for i,m in zip(GROUPS,v["curve"],strict=True)}))
    for model, values in read(ROOT/"e20/controls.json").items():
        for kind, v in values.items():
            if not np.isclose(np.median(v["per_seed"]), v["abs_rho"]):
                raise ValueError(model)
            tables["controls"].append(dict(model=model, condition=kind, abs_rho=v["abs_rho"]))
    for name, v in read(ROOT/"e20/corpus.json").items():
        total = v["digit_comma_digit_per_M"]
        shaped = v["thousands_commas_per_M"]
        if not np.isclose(total-shaped, v["other_digit_comma_digit_per_M"]):
            raise ValueError(name)
        tables["regex"].append(dict(run=name, tokens=v["tokens"], shaped_per_M=shaped,
                                    digit_comma_digit_per_M=total, fraction=shaped/total))
    grouped = defaultdict(list)
    for row in tables["pairs"]:
        for k, v in row.items():
            if k not in ("label","size","fmt","seed","left","right","baseline"):
                grouped[row["label"],row["size"],row["fmt"],k].append(v)
    for (label,size,fmt,k), values in grouped.items():
        tables["summary"].append(dict(label=label,size=size,fmt=fmt,metric=k,**summarize(values)))
    paths = {Path(v["path"]) for v in tables["layers"]}
    paths.update(p.with_suffix(".json") for p in list(paths))
    for stage in ("e18","e20","e21"):
        for pattern in ("*/summary.json", "data_*.json"):
            paths.update((ROOT/stage/"b").glob(pattern))
    paths.update(ROOT/p for p in ("e19/leak_spacing.json","e19/leak_s2.json","e19/patch_dd.json",
                                   "e20/nexttok.json","e20/nexttok_ckpt.json","e20/controls.json",
                                   "e20/probe.json","e20/probe_ckpt.json","e20/corpus.json"))
    tables["inputs"] = [dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest()) for p in sorted(paths)]
    OUT.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (OUT/f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, dict.fromkeys(k for row in rows for k in row), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run()
