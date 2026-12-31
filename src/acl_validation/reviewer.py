"""Compare matched recipe contrasts on common support, including negative controls."""
import csv
import hashlib
from pathlib import Path

import numpy as np

from src.acl_validation.geometry import measure

OUT = Path("results/acl_validation/reviewer")


def export(name, rows):
    with (OUT / (name+".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def paired(path):
    a = path
    b = a.with_name(a.name.replace("dolma1_7__", "dolma1_7-no-code__"))
    x,y = [measure(f) for f in (a,b)]
    return dict(pair=a.stem, path=str(a), sha_full=hashlib.sha256(a.read_bytes()).hexdigest(),
                sha_removed=hashlib.sha256(b.read_bytes()).hexdigest(),
                full=x["beta"], removed=y["beta"], delta=x["beta"]-y["beta"],
                min_count=min(x["min_count"],y["min_count"]),
                bounds=x["bounds"]+y["bounds"], failed=x["failed"]+y["failed"])


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    root=Path("results/e18")
    base={p.stem:paired(p) for p in sorted((root/"a1").glob("dolma1_7__*.npz"))}
    if len(base)!=15:
        raise ValueError("Missing baseline")
    rows, summaries = [], []
    for folder in sorted((root/"c").iterdir()):
        panel=[paired(p) for p in sorted(folder.glob("dolma1_7__*.npz"))]
        if not panel:
            continue
        for r in panel:
            ref=base[r["pair"]]
            r.update(fmt=folder.name, eq_delta=ref["delta"], eq_support=ref["min_count"],
                     eq_failed=ref["failed"], eq_bounds=ref["bounds"])
        rows.extend(panel)
        for threshold in (1,100):
            valid=[r for r in panel if min(r["min_count"],r["eq_support"])>=threshold
                   and not (r["failed"] or r["eq_failed"])]
            if not valid:
                raise ValueError(folder)
            eq, alt=np.array([(r["eq_delta"],r["delta"]) for r in valid]).T
            if not np.isfinite([eq,alt]).all():
                raise ValueError(folder)
            summaries.append(dict(fmt=folder.name, threshold=threshold,available=len(panel),n=len(valid),
                eq_mean=eq.mean(), alt_mean=alt.mean(), alt_median=np.median(alt),
                alt_positive=int(sum(alt>0)), interaction=(eq-alt).mean(),
                interaction_positive=int(sum(eq>alt)), bound_pairs=sum(bool(r["bounds"] or r["eq_bounds"]) for r in valid)))
    trajectory=[paired(p) for p in (root/"a2").glob("dolma1_7__*.npz")]
    if len(trajectory)!=8:
        raise ValueError("Expected eight checkpoints")
    export("trajectory",sorted(trajectory,key=lambda r:int(r["pair"].split("step")[-1])))
    export("pairs",rows)
    export("formats",summaries)


if __name__=="__main__":
    run()
