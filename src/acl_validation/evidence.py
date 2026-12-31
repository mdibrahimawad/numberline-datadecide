"""Retrospective CPU checks of archived recipe, fixed-axis and comparison summaries.

Run python -m src.acl_validation.evidence. All paths relative to the project root.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import Delaunay
from scipy.stats import spearmanr, t

from src.e19_behav import pairs
from src.e19_mech import BASE, DD_CODE

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "3863abada567243a9923b644dc7e435c16809461"
OUT = ROOT / "results/acl_validation/evidence"
MISSING = {"Qwen/Qwen2.5-14B", "Qwen/Qwen2.5-72B", "meta-llama/Llama-3.1-70B"}
PROMPTS = {"spaced": "eqcsp", "joined": "eq", "prose": "prose"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Inputs:
    def __init__(self):
        self.hashes = {}

    def read(self, path):
        data = (ROOT / path).read_bytes()
        self.hashes[path] = hashlib.sha256(data).hexdigest()
        return data.decode()

    def load(self, path):
        return json.loads(self.read(path))

    def combine(self, template, tags):
        data, where = {}, {}
        for tag in tags:
            path = template.format(tag)
            batch = self.load(path)
            require(not data.keys() & batch.keys(), f"duplicate models in {path}")
            data.update(batch)
            where.update(dict.fromkeys(batch, path))
        return data, where


def slopes(counts):
    """OLS uses positive counts. Discrete MLE normalizes over all 1..10000."""
    require(counts.shape == (10001, 2) and np.array_equal(counts[:, 0], np.arange(10001)), "count support")
    require(np.isfinite(counts).all() and (counts >= 0).all() and (counts % 1 == 0).all(), "integer counts")
    x, n = np.log(counts[1:, 0]), counts[1:, 1]
    ok = n > 0
    require(ok.sum() > 1, "insufficient counts")
    ols = np.polyfit(x[ok], np.log(n[ok]), 1)[0]
    mean_log = np.average(x, weights=n)
    mle = brentq(lambda a: np.average(x, weights=np.exp(x*a)) - mean_log, -8, 8)
    return ols, mle


def recipe_rows(inputs):
    root = "results/corpus_alpha_datadecide/"
    metadata = inputs.load("configs/datadecide_data_map.json")
    files = metadata["recipes"]
    data = inputs.load("results/datadecide/confounders.json")["recipes"]
    scores = inputs.load("results/e20/recipes.json")
    e16 = inputs.load("results/e16/beta_target.json")
    e17 = inputs.load("results/e17/results.json")["per_recipe"]
    seed = list(csv.DictReader(io.StringIO(inputs.read(root+"alpha_seed2.csv"))))
    counts_meta = {row["recipe"]: row for row in seed}
    require(len(data) == len(seed) == len(files) == 25, "incomplete recipe data")
    require({r["recipe"] for r in data} == files.keys() == scores.keys() == e16.keys()
            == e17.keys() == counts_meta.keys(), "recipe names differ")
    rows, mixtures = [], []
    for r in data:
        name = r["recipe"]
        meta, paths = counts_meta[name], files[name]["paths"]
        require(r["alpha_source"] == "exact_100b" and meta["seed"] == r["alpha_seed"] == "2", name)
        array = np.loadtxt(io.StringIO(inputs.read(root+"exact_100b_"+name+"/counts_seed_2.csv")),
                           delimiter=",", skiprows=1)
        a, mle = slopes(array)
        n, tokens = int(array[:, 1].sum()), int(meta["sample_tokens"])
        require(n == int(meta["integer_matches"]) and tokens == metadata["sequence_length"]*metadata["train_instances_1b"], name)
        mix = inputs.load(root+name+"/mixture.json")
        total = sum(v["tokens"] for v in mix.values())
        for source, entry in mix.items():
            require(abs(entry["tokens"]/total-entry["share"]) < 1e-9, name)
            mixtures.append(dict(recipe=name, source=source, **entry))
        share = sum(v["share"] for k,v in mix.items() if k.startswith("starcoder/"))
        math = sum(v["share"] for k,v in mix.items() if k.startswith("proof-pile-2/"))
        require((share > 0) == any("/starcoder/" in p for p in paths), name)
        stack_paths = sum("stackexchange" in p for p in paths)
        star_paths = sum("/starcoder/" in p for p in paths)
        beta = {fmt: scores[name][key] for fmt,key in PROMPTS.items()}
        np.testing.assert_allclose([a,mle,share,math,1000*n/tokens,share,beta["joined"],beta["joined"]],
            [float(r[k]) for k in ("alpha_ols","alpha_mle","code_share","math_share","number_density")]
            + [e17[name]["code_share"], e16[name]["beta"], e17[name]["beta"]], atol=1e-7, rtol=0, err_msg=name)
        rows.append(dict(recipe=name, family=e17[name]["family"], paths=len(paths),
                         distinct_paths=len(set(paths)), stackexchange_paths=stack_paths,
                         starcoder_paths=star_paths, count_seed=2, sample_tokens=tokens, integer_matches=n,
                         number_density=1000*n/tokens, alpha_ols=a, alpha_mle=mle, starcoder=share,
                         math_share=math, **beta, spaced_minus_joined=beta["spaced"]-beta["joined"]))
    require(sum(row["starcoder"] > 0 for row in rows) == 7, "dedicated-source support")
    full = Counter(files["dolma1_7"]["paths"])
    subset = Counter(files["dolma1_7-no-code"]["paths"])
    removed = Counter("/".join(p.split("/")[1:3]) for p in (full-subset).elements())
    require(not subset-full and removed == {"starcoder/v0_decontaminated_doc_only":93,
            "redpajama_v1_decon_fix/stackexchange":26}, "check source changes")
    delta = []
    for source,n in sorted(Counter("/".join(p.split("/")[1:3]) for p in full.elements()).items()):
        values = {r["recipe"]:r for r in mixtures if r["source"]==source}
        before = values["dolma1_7"]
        after = values.get("dolma1_7-no-code", dict(tokens=0, share=0))
        delta.append(dict(source=source, paths=n, removed=removed[source], tokens_full=before["tokens"],
                          tokens_without=after["tokens"], share_full=before["share"], share_without=after["share"],
                          change=after["share"]-before["share"]))
    return rows, mixtures, delta


def corr(a,b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a,b)[0,1])


def partial(x,y,*controls):
    h = np.column_stack([np.ones(len(x)), *controls])
    if np.linalg.matrix_rank(h) != h.shape[1] or len(x) <= h.shape[1]+1:
        return None
    obs = np.column_stack([x,y])
    residuals = obs - h @ np.linalg.lstsq(h, obs, rcond=None)[0]
    if np.min(np.linalg.norm(residuals, axis=0)) < 1e-10:
        return None
    return corr(*residuals.T)


def recipe_stats(rows):
    a,m,c,density,math = (np.array([r[k] for r in rows]) for k in
                          ("alpha_ols","alpha_mle","starcoder","number_density","math_share"))
    family = np.array([r["family"] for r in rows])
    pos = c>0
    summary, omitted = [], []
    for fmt in [*PROMPTS,"spaced_minus_joined"]:
        y = np.asarray([r[fmt] for r in rows])
        require(np.isfinite(y).all(), fmt)
        exclusions = {r["recipe"]:np.arange(len(rows)) == i for i,r in enumerate(rows)}
        exclusions.update({"family:"+f:(family==f) for f in sorted(set(family))})
        for f in ("dolma","dclm"):
            exclusions["lineage:"+f] = np.isin(family, [f,"mix"])
        for label, test in exclusions.items():
            keep = ~test
            r = dict(format=fmt, omitted=label, n=int(keep.sum()), n_positive=int(pos[keep].sum()),
                     share_r=corr(c[keep],y[keep]), partial_alpha=partial(a[keep],y[keep],c[keep]))
            # Only assess absolute errors inside the training fold's joint predictor hull.
            x = np.column_stack([c,a])
            if r["partial_alpha"] is not None:
                supported = test & (Delaunay(x[keep]).find_simplex(x, tol=1e-10)>=0)
                r["n_supported"] = int(supported.sum())
                if supported.any():
                    for k,name in [(1,"mae_share"),(2,"mae_both")]:
                        h = np.column_stack([np.ones(len(x)),x[:,:k]])
                        pred = h[supported] @ np.linalg.lstsq(h[keep],y[keep],rcond=None)[0]
                        r[name] = np.abs(y[supported]-pred).mean()
                    r["mae_both_minus_share"] = r["mae_both"]-r["mae_share"]
            omitted.append(r)
        loo = [r for r in omitted if r["format"] == fmt and r["n"] == len(rows)-1 and ":" not in r["omitted"]]
        for label,ix in [("all",np.ones(len(y),bool)),("zero",~pos),("positive",pos),("mixed",family=="mix")]:
            u,v,s = a[ix],y[ix],c[ix]
            r = dict(format=fmt, subset=label, n=len(u), alpha_min=u.min(), alpha_max=u.max(),
                     share_min=s.min(), share_max=s.max(), mean=v.mean(), sd=v.std(ddof=1),
                     alpha_share=corr(u,s), partial_alpha=partial(u,v,s))
            for key,z in [("alpha",u),("mle",m[ix]),("share",s)]:
                r[key+"_r"] = corr(z,v)
                r[key+"_rho"] = spearmanr(z,v).statistic if np.ptp(z) else None
            if label == "all":
                z = np.arctanh(r["partial_alpha"])
                lo,hi = np.tanh(z+np.array([-1,1])*1.96/np.sqrt(len(u)-4))
                r.update(iid_partial_lo=lo,iid_partial_hi=hi, partial_indicator=partial(u,v,s>0),
                         partial_math=partial(u,v,s,math), partial_math_density=partial(u,v,s,math,density),
                         alpha_slope_given_share=np.linalg.lstsq(np.column_stack([np.ones(len(u)),u,s]),v,rcond=None)[0][1])
                for field in ["share_r","partial_alpha"]:
                    vals = [w[field] for w in loo]
                    r["loo_"+field+"_min"],r["loo_"+field+"_max"] = min(vals),max(vals)
            summary.append(r)
    return summary, omitted


def interval(d):
    d = np.asarray(d)
    require(d.shape == (5,) and np.isfinite(d).all(), "five paired prompt seeds required")
    h = t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5)
    return d.mean(),d.mean()-h,d.mean()+h


def family(name):
    if name in ("base","dd_code") or "DataDecide" in name:
        return "DataDecide"
    for token in ("pythia","gpt2","Llama","Qwen","OLMo","gemma"):
        if token in name:
            return token
    raise ValueError(name)


def public(inputs):
    fx,original = inputs.combine("results/e19/leak_{}.json", ["fx0","fx1","fx2","fxhuge"])
    leak,reruns = inputs.combine("results/e21/leak_{}.json", ["small","mid","gated","huge"])
    saved = inputs.load("results/e21/intervals.json")
    ref = {r["model"]:r for r in saved}
    require(len(fx)==23 and len(leak)==len(saved)==20 and leak.keys()==ref.keys()==fx.keys()-MISSING,
            "model inventory changed")
    models, draws, intervals, verdicts = [], [], [], []
    for name,m in sorted(fx.items()):
        fam = family(name)
        group = "attached" if fam in ("DataDecide","pythia","gpt2") else "separate"
        identifier = {"base":"@".join(BASE),"dd_code":"@".join(DD_CODE)}.get(name,name)
        row = dict(model=name, identifier=identifier, family=fam, group=group, e19=original[name],
                   e21=reruns.get(name,"missing (disk full per deviations log)"))
        for key in ("eq","eqcsp","eqsemi","eqlastsp"):
            row[key] = m[f"fixeddir_{key}_from_prose"]["beta_fixed"]
        row["spaced_minus_joined"] = row["eqcsp"]-row["eq"]
        row["semi_minus_joined"] = row["eqsemi"]-row["eq"]
        models.append(row)
        if name not in leak:
            continue
        require(ref[name]["group"] == group and ref[name]["n_seeds"] == 5, name)
        values = []
        for fmt in ("eq","eqcsp","eqsemi"):
            rec = leak[name][f"fixeddir_{fmt}_from_prose"]
            require(rec["seeds"]==list(range(45,50)) and len(rec["per_seed"])==5, name)
            values.append(np.array([z["beta_fixed"] for z in rec["per_seed"]]))
        j,s,h = values
        for i in range(5):
            draws.append(dict(model=name, prompt_seed=i+45, joined=j[i], spaced=s[i], semi=h[i]))
        for label,d in [("planned_joined_minus_spaced",j-s),("reported_spaced_minus_joined",s-j),
                        ("exploratory_semi_minus_joined",h-j)]:
            mean,lo,hi = interval(d)
            if label.startswith("reported"):
                np.testing.assert_allclose([mean,lo,hi], [ref[name][k] for k in ("gap","lo","hi")],
                                           rtol=0, atol=2e-5, err_msg=name)
            intervals.append(dict(model=name,family=fam,group=group,contrast=label,n=5,mean=mean,lo=lo,hi=hi))
    for group in ("attached","separate"):
        total = sum(r["group"]==group for r in models)
        for label in sorted({r["contrast"] for r in intervals}):
            subset = [r for r in intervals if r["group"]==group and r["contrast"]==label]
            yes = sum(r["lo"]>0 for r in subset)
            literal = group=="separate" and label.startswith("planned")
            verdicts.append(dict(group=group, contrast=label, available=len(subset), total=total,
                                 above_zero=yes, below_zero=sum(r["hi"]<0 for r in subset),
                                 max_if_missing_positive=yes+total-len(subset),
                                 planned_result=("pass" if 2*yes>=len(subset) else "fail") if literal else "descriptive"))
    return models, draws, intervals, verdicts


def behavior(inputs):
    data,where = inputs.combine("results/e19/behav_{}.json", ["big0","big1","big2","huge"])
    del data["EleutherAI/pythia-160m"]  # below 6.9B
    ps = pairs()
    n = len(ps)
    same = sum(len(str(a)) == len(str(b)) for a,b in ps)
    require(len(data)==11 and n==600, "large-model task coverage")
    rows = []
    for name,m in sorted(data.items()):
        row = dict(model=name,family=family(name),source=where[name],n=n,n_same=same,
                   first_larger=sum(a>b for a,b in ps),unique_pairs=len(set(ps)))
        for task in ("max","min"):
            for fmt in ("join","sp"):
                key = task+"_"+fmt
                s = m[key]
                np.testing.assert_allclose(s["acc"], (same*s["acc_same_digits"]+(n-same)*s["acc_diff_digits"])/n)
                for metric in ("acc","acc_same_digits","acc_diff_digits","margin"):
                    row[key+"_"+metric] = s[metric]
        for metric in ("acc","acc_same_digits","acc_diff_digits","margin"):
            for fmt in ("join","sp"):
                row[fmt+"_"+metric] = np.mean([row[k+"_"+fmt+"_"+metric] for k in ("max","min")])
            row["gap_"+metric] = row["sp_"+metric]-row["join_"+metric]
        rows.append(row)
    return rows


def family_summary(rows,metric):
    out = []
    families = sorted({r["family"] for r in rows})
    for label in ["all"]+families+["omit:"+f for f in families]:
        gaps = np.array([r[metric] for r in rows if label=="all" or r["family"]==label or
                         (label.startswith("omit:") and r["family"]!=label[5:])])
        out.append(dict(selection=label,metric=metric,n=len(gaps),positive=sum(gaps>0),negative=sum(gaps<0),
                        ties=sum(gaps==0),median=np.median(gaps),mean=gaps.mean()))
    return out


def run(out=OUT):
    inputs = Inputs()
    rows,mixes,delta = recipe_rows(inputs)
    stats,loo = recipe_stats(rows)
    models,draws,intervals,verdicts = public(inputs)
    beh = behavior(inputs)
    require({r["model"] for r in beh} <= {r["model"] for r in models}, "unknown behavior model")
    groups = [row for data,metrics in [(models,["spaced_minus_joined","semi_minus_joined"]),
                                      (beh,["gap_acc","gap_acc_same_digits","gap_acc_diff_digits"])]
              for metric in metrics for row in family_summary(data,metric)]
    tables = dict(recipes=rows, mixtures=mixes, matched_sources=delta, associations=stats, exclusions=loo, public_models=models,
                  e21b_prompt_seeds=draws, e21b_intervals=intervals, e21b_verdicts=verdicts,
                  behavior=beh, family_summary=groups)
    out.mkdir(parents=True,exist_ok=True)
    for name,records in tables.items():
        columns = dict.fromkeys(k for r in records for k in r)
        with (out/(name+".csv")).open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns,lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    for p in ("src/e19_behav.py","src/e19_mech.py","experiments/E21_review/PREREG_E21.md",
              "experiments/PLANS_AND_DEVIATIONS.md","runpod_jobs/e21.sh","modal_app/corpus_alpha_app.py"):
        inputs.read(p)
    (out/"provenance.json").write_text(json.dumps(dict(baseline=BASELINE,sha256=inputs.hashes,
        notes=[
            "Retrospective summary audit. Blank values are unidentified or unsupported. Recipe dependence makes iid Fisher bounds illustrative only.",
            "DataDecide 1B default. E20 stored robust beta. E04 reconstructed seed 2, 2048-token file chunks, dropped tails, shuffled prefix. Counts do not prove actual optimizer exposure.",
            "OLS and discrete MLE on magnitudes 1..10000. Density includes zero per 1000 tokens. Original word-boundary extraction counts 1,482 and f(1,482) alike as 1 and 482.",
            "StarCoder and Proof-Pile-2 shares are full mixture metadata. Zero dedicated share allows incidental code. Removing code also removes 26 StackExchange files alongside 93 StarCoder files. Other paths retain multiplicities but are reweighted.",
            "Families follow E17. Lineage exclusions remove mixes with the parent. MAE limited to joint alpha/share training hull. Linear adjustment cannot rule out all frequency effects.",
            "E19 fixed prose axis, differences of archived medians. E21-B means and paired t intervals over prompt seeds 45-49, overlapping E19. Original separate-token rule requires at least half above zero. Reversed sign is descriptive only.",
            "Group labels follow published tokenizer grouping without live token verification. E21 launcher requests bf16 for huge, fp32 elsewhere. Actual run dtype and default model hashes unavailable.",
            "E19 comparison averages max and min, gap spaced minus joined. Total log probability uses separately tokenized answers. Equal digit length need not imply equal token count. Item outcomes, ties and paired uncertainty unavailable."
        ]),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
