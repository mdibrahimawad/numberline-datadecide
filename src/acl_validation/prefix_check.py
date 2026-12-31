"""Offline sensitivity on ordinary contexts where prefix widths 3 and 4 use equal token counts."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from src.acl_validation.parsing import SEEDS, REVISIONS, components, fingerprint


def masks(folder):
    raw = gzip.decompress((folder/"inputs.jsonl.gz").read_bytes())
    digest = json.loads(Path("experiments/acl_validation/parsing_manifest.json").read_text())["inputs_sha256"]
    if fingerprint(raw)!=digest:
        raise ValueError("Wrong input order")
    rows=[json.loads(x) for x in raw.splitlines()]
    for i, seed in enumerate(SEEDS):
        panel=rows[6000*i+1200:6000*(i+1)]
        keep=[]
        for j in range(50):
            row=panel[j*96:j*96+48]
            same=[]
            for k in range(6):
                a,b=row[8*k+2],row[8*k+4]
                if (a["k"],b["k"],a["seed"],a["panel"])!=(3,4,seed,"ordinary"):
                    raise ValueError("Unexpected design")
                same.append(a["prefix_tokens"]==b["prefix_tokens"])
                if same[-1] and (a["length"],a["sep_index"])!=(b["length"],b["sep_index"]):
                    raise ValueError("Position mismatch")
            if len(set(same))!=1:
                raise ValueError("Inconsistent context")
            keep.append(same[0])
        yield seed,np.array(keep)


def jump(predictions,keep):
    scores=predictions.mean(0)[600:].reshape(50,2,6,4,2)
    return float(components(scores[keep,0].mean(0))["H"])


def analyze(folder,results):
    mask=list(masks(folder))
    rows=[]
    for size in REVISIONS:
        meta=json.loads((results/f"full_{size}.json").read_text())
        path=results/f"scores_{size}.npz"
        if meta["scores_sha256"]!=fingerprint(path.read_bytes()) or meta["sha256"]!=json.loads(
                Path("experiments/acl_validation/parsing_manifest.json").read_text())["inputs_sha256"]:
            raise ValueError("Wrong scores")
        with np.load(path,allow_pickle=False) as scores:
            for i,(seed,keep) in enumerate(mask):
                a,b=[scores[f"{arm}_{seed}"] for arm in ("no_code","code")]
                for name,use in (("all",np.ones(50,bool)),("equal",keep),("different",~keep)):
                    x,y=jump(a,use),jump(b,use)
                    if name=="all":
                        np.testing.assert_allclose(x-y,meta["contrasts"]["ordinary"]["T"]["seeds"][i],atol=1e-7)
                    rows.append(dict(size=size,seed=seed,subset=name,contexts=sum(use),
                                     no_code=x,code=y,difference=x-y))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frozen",type=Path)
    p.add_argument("results",type=Path)
    args=p.parse_args()
    rows=analyze(args.frozen,args.results)
    with (args.results/"prefix_sensitivity.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
