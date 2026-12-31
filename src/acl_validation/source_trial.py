"""One-node, blocked, fixed-dose continuation experiment. See SOURCE.md."""
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
from scipy.stats import t

from src.acl_validation.parsing import REVISIONS, TOKEN_SHA, repository

ARMS = ('00','10','01','11')
ACCUM = 4
LR = 3e-5
ROOT = Path('trial')
DATA = Path('data')
REV = REVISIONS['300M']['no_code']
REPO = repository('300M','no_code')


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def mix(arrays, arm, batches):
    base, sc, se = arrays
    if arm not in ARMS or batches > len(base) or batches % ACCUM:
        raise ValueError('Invalid arm or dose')
    x = base[:batches].copy()
    if arm[0]=='1':
        x[:,0] = sc[:batches]
    if arm[1]=='1':
        x[:,int(arm[0])] = se[:batches]  # exact shared C4 background in 10 vs 01
    return x


def budget(seconds, per_batch, overhead):
    # Conservative allowance for evaluation, reload, checkpoint I/O and jitter.
    for n in (8192,4096,2048):
        if 20 * (overhead + per_batch*n) * 1.30 + 300 <= seconds:
            return n
    raise RuntimeError('Even 5 matched blocks at minimum dose look too slow. No training launched.')


def contrasts(values):
    a,b,c,d = (values[k] for k in ARMS)
    return dict(swap=b-c, starcoder=(b-a+d-c)/2, stackexchange=(c-a+d-b)/2,
                sc_alone=b-a, se_alone=c-a, sc_given_se=d-c, se_given_sc=d-b,
                both=d-a, interaction=d-b-c+a)


def report(blocks):
    if len(blocks)!=5:
        raise ValueError('All five seed blocks required')
    out = {}
    for mode in ('unfiltered','filtered','common'):
        for key in ('beta','p3'):
            name = f'{mode}_{key}'
            rows = [{a:b[a][mode][key] for a in ARMS} for b in blocks]
            if any(x is None or not math.isfinite(x) for r in rows for x in r.values()):
                out[name] = {'unavailable': True}
                continue
            diffs = [contrasts(row) for row in rows]
            out[name] = {}
            for contrast in diffs[0]:
                v = np.array([r[contrast] for r in diffs])
                m = float(v.mean())
                h = float(t.ppf(.975,4)*v.std(ddof=1)/math.sqrt(5))
                out[name][contrast] = dict(per_seed=v.tolist(), mean=m, ci95=[m-h,m+h],
                    leave_one_out=((5*m-v)/4).tolist())
    return out


def train(model, x, seed, bf16, pilot=False):
    import torch
    torch.manual_seed(seed)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(.9,.95), weight_decay=.1)
    device = next(model.parameters()).device
    steps = len(x)//ACCUM
    trace = []
    for s in range(steps):
        lr = LR * min(1., (s+1)/max(1, steps//20)) * (.55+.45*math.cos(math.pi*s/steps))
        opt.param_groups[0]['lr'] = lr
        opt.zero_grad(set_to_none=True)
        total = 0.
        for batch in x[s*ACCUM:(s+1)*ACCUM]:
            ids = torch.as_tensor(batch.astype(np.int64),device=device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                logits = model(input_ids=ids,use_cache=False).logits
            loss = torch.nn.functional.cross_entropy(
                logits[:,:-1].float().flatten(0,1), ids[:,1:].flatten()) / ACCUM
            loss.backward()
            total += loss.detach()
            del logits, loss
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if s%50==0 or s==steps-1:
            trace.append(dict(step=s+1, lr=lr, loss=float(total), grad_norm=float(norm)))
            if not pilot:
                print(trace[-1],flush=True)
    opt.zero_grad(set_to_none=True)
    return trace


def main():
    import torch
    import hf_olmo  # Register model classes
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.acl_validation.source_eval import evaluate, summarize
    from src.acl_validation.source_data import SEEDS, load_seed
    deadline = int(os.environ['TRIAL_DEADLINE'])
    if not torch.cuda.is_available() or len(SEEDS)!=5:
        raise RuntimeError('Need one GPU and five blocks')
    if shutil.disk_usage('.').free < 34*2**30:
        raise RuntimeError('Reserve 34 GiB for final weights and measurements')
    ROOT.mkdir(exist_ok=False)
    tok_path = hf_hub_download(REPO,'tokenizer.json',revision=REV)
    if hashlib.sha256(Path(tok_path).read_bytes()).hexdigest()!=TOKEN_SHA:
        raise ValueError('Tokenizer mismatch')
    tok = AutoTokenizer.from_pretrained(REPO,revision=REV)
    torch.backends.cuda.matmul.allow_tf32 = False
    bf16 = torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported()
    def fresh():
        m,info = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, torch_dtype=torch.float32,
                    use_safetensors=True, output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise ValueError(info)
        m.config.use_cache = False
        return m.cuda()

    arrays = load_seed(DATA, SEEDS[0])
    start = time.monotonic()
    model = fresh()
    evaluate(model,tok,ROOT/'baseline.npz')
    torch.cuda.synchronize()
    overhead = time.monotonic()-start+20
    start = time.monotonic()
    train(model,mix(arrays,'11',64),SEEDS[0],bf16,pilot=True)
    torch.cuda.synchronize()
    rate = (time.monotonic()-start)/64
    del model
    print('Pilot seconds per batch',rate,'overhead',overhead,flush=True)
    n = budget(deadline-time.time(),rate,overhead)
    order = [random.Random(seed).sample(ARMS,4) for seed in SEEDS]
    plan = dict(seeds=list(SEEDS), order=order, batches=n, tokens=n*2048, steps=n//ACCUM,
                lr=LR, bf16=bf16, gpu=torch.cuda.get_device_name(), base=REPO, revision=REV,
                seconds_per_batch=rate, overhead=overhead, deadline=deadline,
                data_sha256=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest())
    write(ROOT/'plan.json',plan)
    print(plan,flush=True)
    weights = Path('weights')
    weights.mkdir(exist_ok=False)
    blocks = []
    for seed,arms in zip(SEEDS,order):
        arrays = load_seed(DATA,seed)
        paths = {}
        for arm in arms:
            if time.time()+n*rate+overhead >= deadline:
                raise TimeoutError('Insufficient time for next arm. Retain completed outputs.')
            name = f'{seed}_{arm}'
            print('Starting',name,flush=True)
            start = time.monotonic()
            model = fresh()
            x = mix(arrays,arm,n)
            trace = train(model,x,seed,bf16)
            model.save_pretrained(weights/name, safe_serialization=True)
            paths[arm] = ROOT/(name+'.npz')
            evaluate(model,tok,paths[arm])
            del model
            write(ROOT/(name+'.json'),dict(seconds=time.monotonic()-start, trace=trace,
                tokens_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        block = summarize(paths)
        write(ROOT/f'block_{seed}.json',block)
        blocks.append(block)
    write(ROOT/'effects.json',report(blocks))


if __name__=='__main__':
    main()
