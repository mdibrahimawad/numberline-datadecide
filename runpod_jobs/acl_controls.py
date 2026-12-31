"""Two independent reviewer controls. Use from the existing RunPod project root."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.acl_validation import parsing as p
from src.acl_validation.acquire import extract
from src.beta_fine import band

SEEDS = tuple(range(9201, 9206))
N = 54


def design(tok, seed):
    """Two nested 3/4-digit pairs per context. Only the final separator changes within width."""
    rng = p.generator(seed)
    count = lambda s: len(tok.encode(str(s), add_special_tokens=False).ids)
    pools = {(k,c): [n for n in range(100,1000)
                     if count(n)==c and count(1000*k+n)==2]
             for k in range(1,10) for c in (1,2)}
    leads = rng.permutation(np.tile(np.arange(1,10), N//9))
    for i,lead in enumerate(leads):
        a,b = rng.integers(1000,10000,2)
        ns = [int(rng.choice(band(g))) for g in p.BANDS]
        for c in (2,1):
            suffix = int(rng.choice(pools[lead,c]))
            for g,n in zip(p.BANDS,ns):
                for prefix in (suffix,1000*lead+suffix):
                    for sep in ",;":
                        row=p.encode(tok,dict(seed=seed,row=i,band=g,n=n,panel=str(c),
                            k=len(str(prefix)),sep=sep,prompt=f"{a}={a},{b}={b},{prefix}={prefix}{sep}{n}="))
                        yield row


def check(rows):
    if len(rows)!=N*48:
        raise ValueError("Incomplete design")
    for i in range(0,len(rows),48):
        for g in range(6):
            group=[rows[i+24*j+4*g+k] for j in range(2) for k in range(4)]
            if len({(tuple(r["target_ids"]),r["final_id"]) for r in group})!=1:
                raise ValueError("Target tokenization")
            for x,y in zip(group[::2],group[1::2]):
                s=x["sep_index"]
                if y["sep_index"]!=s or x["ids"][:s]+x["ids"][s+1:]!=y["ids"][:s]+y["ids"][s+1:]:
                    raise ValueError("Separator pair")
            start=group[0]["sep_index"]
            if [r["sep_index"]-start for r in group]!=[0]*4+[-2,-2,0,0]:
                raise ValueError("Position mismatch")


def freeze(path,folder):
    from tokenizers import Tokenizer
    if p.fingerprint(path.read_bytes())!=p.TOKEN_SHA:
        raise ValueError("Tokenizer")
    tok=Tokenizer.from_file(str(path))
    rows=[]
    for seed in SEEDS:
        trials=list(design(tok,seed))
        check(trials)
        refs=[p.encode(tok,r) for shift in (100,200) for r in p.reference(seed+shift)]
        rows.extend(refs+trials)
    raw=json.dumps(rows,separators=(",",":")).encode()
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"design.gz").write_bytes(gzip.compress(raw,mtime=0))
    meta=dict(rows=len(rows),digest=p.fingerprint(raw),revisions=p.REVISIONS,
              tokenizer=p.TOKEN_SHA,seeds=SEEDS,source=p.fingerprint(Path(__file__).read_bytes()))
    (folder/"control.json").write_text(json.dumps(meta,indent=2)+"\n")


def jumps(pred):
    x=pred[:,600:].mean(0).reshape(N,2,6,2,2).mean(0)
    # panel, target length, prefix width, separator
    cells=x.reshape(2,3,2,2,2).mean(2)
    delta=cells[...,0]-cells[...,1]
    parts=(delta[:,:,0]-delta[:,:,1])*np.array([-.5,1.,-.5])
    return parts


def load(size,arm,checkpoint=None):
    import torch
    import hf_olmo
    from transformers import AutoModelForCausalLM
    kwargs=dict(revision=p.REVISIONS[size][arm]) if checkpoint is None else dict(local_files_only=True)
    model,info=AutoModelForCausalLM.from_pretrained(str(checkpoint or p.repository(size,arm)),
        torch_dtype=torch.float32,use_safetensors=True,output_loading_info=True,**kwargs)
    if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
        raise ValueError(str(info))
    return model.eval().cuda()


def public(folder,size):
    import torch
    meta=json.loads((folder/"control.json").read_text())
    raw=gzip.decompress((folder/"design.gz").read_bytes())
    if (p.fingerprint(raw)!=meta["digest"] or p.fingerprint(Path(__file__).read_bytes())!=meta["source"]
            or p.REVISIONS!=meta["revisions"]):
        raise ValueError("Changed inputs")
    rows=json.loads(raw)
    out=folder/f"public_{size}.json"
    if out.exists():
        raise FileExistsError(out)
    report, saved, contrasts={}, {}, []
    for arm in ("no_code","code"):
        model=load(size,arm)
        report[arm]=[]
        parts=[]
        for seed,block in zip(SEEDS,np.array_split(np.asarray(rows,dtype=object),5),strict=True):
            check(block[1200:])
            truth=np.log10([r["n"] for r in block])
            states=extract(model,block,32)
            pred=np.stack([p.probe(h[:600],truth[:600],h[600:])[0] for h in states])
            saved[f"{arm}_{seed}"]=pred
            parts.append(jumps(pred))
            report[arm].append(dict(seed=seed,contributions=parts[-1].tolist(),
                validation=p.calibration(pred.mean(0)[:600],truth[600:1200]),
                transfer=p.calibration(pred.mean(0)[600:],truth[1200:])))
            del states
            print(size,arm,seed,"complete",flush=True)
        contrasts.append(np.sum(parts,axis=2))
        del model
        torch.cuda.empty_cache()
    diff=contrasts[0]-contrasts[1]
    report.update(equal=p.interval(diff[:,0]),split=p.interval(diff[:,1]),
                  equal_minus_split=p.interval(diff[:,0]-diff[:,1]),digest=meta["digest"],
                  gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    payload=json.dumps(report,indent=2,allow_nan=False)
    np.savez_compressed(folder/f"public_{size}.npz",**saved)
    out.write_text(payload)


def summarize_pair(pc,success,n,g):
    """Axes stay frozen on all draws, including when restricting to joint successes."""
    from src.acl_validation.geometry import profile,G
    out={}
    for name,mask in (("all",np.ones(len(g),bool)),("joint",success.all(0))):
        counts=np.bincount(g[mask],minlength=10)
        row=dict(counts=counts.tolist())
        if min(counts[list(G)])>0:
            for label,layers in zip(("joined","spaced"),pc,strict=True):
                fits=[profile(np.log10(n[mask])-1,g[mask],v[mask,None]) for v in layers]
                row[label]={k:float(np.mean([f[k] for f in fits])) for k in ("beta","p3","rho")}
                row[label]["bounds"]=sum(int(f["bound_distance"]<.01) for f in fits)
        out[name]=row
    return out


def matched(folder,size,root,seed):
    from transformers import AutoTokenizer
    import torch
    from sklearn.decomposition import PCA
    from src.beta_fine import filtered_prompts,generate_first_integers
    suffix="_1B" if size=="1B" else ""
    paths=[root/f"code_{arm}_s{seed}{suffix}"/"t100" for arm in ("commajoin","commasp")]
    if not all((d/"config.json").is_file() and list(d.glob("*.safetensors")) for d in paths):
        raise ValueError(f"Both trained checkpoints required: {paths}")
    out=folder/f"paired_{size}_s{seed}.json"
    if out.exists():
        raise FileExistsError(out)
    import hf_olmo
    tok=AutoTokenizer.from_pretrained(p.repository(size,"no_code"),revision=p.REVISIONS[size]["no_code"])
    saved,results,hashes={}, {}, []
    for arm,d in enumerate(paths):
        with_hash={}
        for file in sorted(d.glob("*.safetensors")):
            with file.open("rb") as stream:
                h=hashlib.sha256()
                for chunk in iter(lambda:stream.read(2**20),b""):
                    h.update(chunk)
                with_hash[file.name]=h.hexdigest()
        if with_hash in hashes:
            raise ValueError("Identical weights")
        hashes.append(with_hash)
        model=load(size,None,d)
        for fmt in ("eq","eqcsp"):
            for s in (45,46,47):
                prompts,n,g,_=filtered_prompts(None,None,None,s,100,8,100,32,fmt,False)
                rows=[]
                for prompt in prompts:
                    ids=tok(prompt,add_special_tokens=True)["input_ids"]
                    rows.append(dict(ids=ids,length=len(ids)))
                states=extract(model,rows,32)
                pc=np.stack([PCA(n_components=1,svd_solver="full").fit_transform(h)[:,0] for h in states])
                del states
                success=np.array([a==b for (a,_),b in zip(
                    generate_first_integers(model,tok,"cuda",prompts,8,32),n,strict=True)])
                key=f"{fmt}_{s}"
                digest=p.fingerprint(json.dumps(rows).encode())
                if arm==0:
                    results[key]=dict(input_sha=digest)
                    saved[key+"_n"],saved[key+"_g"]=n,g
                elif results[key]["input_sha"]!=digest:
                    raise ValueError("Prompt mismatch")
                saved[f"{key}_pc{arm}"]=pc
                saved[f"{key}_copy{arm}"]=success
                if arm==1:
                    results[key].update(summarize_pair([saved[key+"_pc0"],pc],
                        np.stack([saved[key+"_copy0"],success]),n,g))
                print(size,seed,arm,key,"complete",flush=True)
        del model
        torch.cuda.empty_cache()
    for fmt in ("eq","eqcsp"):
        for panel in ("all","joint"):
            rows=[results[f"{fmt}_{s}"][panel] for s in (45,46,47)]
            if all("joined" in r for r in rows):
                results[f"{fmt}_{panel}"]={k:float(np.median([r["joined"][k] for r in rows])-
                    np.median([r["spaced"][k] for r in rows])) for k in ("beta","p3")}
    payload=json.dumps(dict(size=size,seed=seed,weights=hashes,results=results),allow_nan=False,indent=2)
    np.savez_compressed(out.with_suffix(".npz"),**saved)
    out.write_text(payload)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode", choices=["public","paired"])
    parser.add_argument("size", choices=list(p.REVISIONS))
    parser.add_argument("--root",type=Path)
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    folder=Path("review_controls")
    folder.mkdir(exist_ok=True)
    if args.mode=="public":
        public(folder,args.size)
    else:
        if args.root is None or args.seed not in range(5 if args.size=="300M" else 3):
            parser.error("Provide --root and --seed for an archived training pair")
        matched(folder,args.size,args.root,args.seed)
