"""Retrospective prompt interactions, always paired within training seed."""
import csv
from collections import defaultdict

import numpy as np

from src.acl_validation.training import OUT, J, S, H, summarize


def records(name):
    with (OUT / (name+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def panels():
    trajectory = {(r["stage"], r["run"], r["tag"]): r for r in records("trajectory")}
    for stage, size, suffix, n, other, tests in (
        ("e18","300M","",5,S,["prose"]),
        ("e18","1B","_1B",3,S,["prose"]),
        ("e18","300M","",5,H,["prose"]),
        ("e20","300M","",3,H,["prose","eqsemi","eqcsp"]),
    ):
        for seed in range(n):
            for tag in ("t000","t033","t066","t100"):
                a,b = [trajectory[stage,f"{arm}_s{seed}{suffix}",tag] for arm in (J,other)]
                if any(a[k]!=b[k] for k in ("step","tokens","lr")):
                    raise ValueError("Unmatched training schedules")
                for test in tests:
                    if test!="prose" and tag in ("t033","t066"):
                        continue
                    eq, alt = [float(a[k])-float(b[k]) for k in ("eq",test)]
                    if tag=="t000" and max(abs(eq),abs(alt))>1e-6:
                        raise ValueError("Different starting readouts")
                    yield (stage,size,other,test,tag), seed, eq, alt
    for row in records("unfiltered"):
        for test in ("prose","eqlastsp","eqsemi"):
            yield ("e19","300M",S,test,"t100"),int(row["seed"]),float(row["eq"]),float(row[test])


def run():
    tables = defaultdict(list)
    groups = defaultdict(dict)
    for key, seed, eq, alt in panels():
        stage,size,other,test,tag=key
        info=dict(stage=stage,size=size,other_training=other,other_test=test,tag=tag)
        if seed in groups[key] or not np.isfinite([eq,alt]).all():
            raise ValueError((key,seed))
        groups[key][seed]=(eq,alt)
        tables["specificity_pairs"].append(dict(**info,seed=seed,eq=eq,alternate=alt,interaction=eq-alt))
    for (stage,size,other,test,tag), rows in groups.items():
        n = 5 if stage=="e18" and size=="300M" else 3
        if set(rows)!=set(range(n)):
            raise ValueError("Missing seed")
        x,y=np.array(list(rows.values())).T
        tables["specificity"].append(dict(stage=stage,size=size,other_training=other,other_test=test,tag=tag,
                                          eq=x.mean(),alternate=y.mean(),**summarize(x-y)))
    for name, rows in tables.items():
        with (OUT/(name+".csv")).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run()
