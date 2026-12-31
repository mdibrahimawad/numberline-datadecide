"""One loaded OLMo per checkpoint. Batch only equal lengths, with no padding."""

from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import torch

from design import REVS, check, repo

CONDITIONS = ("clean", "donor", "swap", "restore", "identity", "sham")


def get_model(key, device="cuda", local=None):
    import hf_olmo  # noqa: F401 - registers the OLMo architecture on load
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    kw = {} if local else {"revision": REVS[key]}
    model, info = AutoModelForCausalLM.from_pretrained(
        local or repo(key),
        use_safetensors=True,
        output_loading_info=True,
        torch_dtype=torch.float32,
        trust_remote_code=False,
        **kw,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        check(not info.get(k), f"Invalid checkpoint {k}: {info.get(k)}")
    check(len(model.model.transformer.blocks) == 16, "Expected 16 transformer blocks")
    return model.eval().to(device)


def batches(rows, batch, patch=False):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[len(r["ids"]), r["pos"] if patch else 0].append(i)
    for ix in groups.values():
        for start in range(0, len(ix), batch):
            yield ix[start : start + batch]


def log_scores(core, x, starts):
    """Teacher force candidate tokens including the leading space and terminal newline."""
    logits = core(input_ids=x[:, :-1], use_cache=False).logits
    lengths = x.shape[1] - starts
    steps = torch.arange(int(lengths.max()), device=x.device)
    idx = starts[:, None] + steps
    valid = idx < x.shape[1]
    i = torch.arange(len(x), device=x.device)[:, None]
    j = idx.clamp_max(x.shape[1] - 1)
    selected = logits[i, j - 1].float()
    lp = selected.gather(2, x[i, j, None]).squeeze(-1) - selected.logsumexp(-1)
    return lp.masked_fill(~valid, 0).sum(1)



@torch.inference_mode()
def score(model,rows,batch=12):
 out=np.empty((len(rows),2),dtype=np.float32)
 device=next(model.parameters()).device
 for ix in batches(rows,batch):
  x=torch.tensor([rows[i]['ids'] for i in ix],device=device)
  starts=torch.tensor([rows[i]['start'] for i in ix],device=device)
  v=log_scores(model.model,x,starts)
  out[ix]=torch.stack([v,v/(x.shape[1]-starts)],1).cpu().numpy()
 check(np.isfinite(out).all() and out.max()<=1e-5,'Bad likelihood')
 return out
