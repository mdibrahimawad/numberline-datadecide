"""Offline design freeze, then two separately gated Modal stages. See PARSING.md."""
import datetime
import gzip
import io
import math
import json
import time
from pathlib import Path

import modal

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.49.0", "ai2-olmo==0.6.0",
                      "tokenizers==0.21.4", "numpy==1.26.4", "scipy==1.14.1",
                      "scikit-learn==1.6.1", "accelerate==1.4.0", "safetensors==0.5.3",
                      "huggingface-hub==0.29.3")
         .env({"OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
         .add_local_python_source("src"))
app = modal.App("acl-prefix-diagnostic", image=image)


def extract(model, rows, batch):
    import numpy as np
    import torch
    grouped = {}
    for i, row in enumerate(rows):
        grouped.setdefault(row["length"], []).append(i)
    out = None
    with torch.inference_mode():
        for indices in grouped.values():
            for start in range(0, len(indices), batch):
                ix = indices[start:start+batch]
                ids = torch.tensor([rows[i]["ids"] for i in ix], device="cuda")
                hs = model(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states
                if len(hs) != 17:
                    raise ValueError(f"Expected 16 blocks, got {len(hs)-1}")
                block = torch.stack([h[:, -1] for h in hs[5:12]]).float().cpu().numpy()
                if out is None:
                    out = np.empty((7, len(rows), block.shape[-1]), np.float32)
                out[:, ix] = block
                del hs
    return out


def run_pair(size: str, packed: bytes, digest: str, pilot: bool, batch: int):
    import numpy as np
    import torch
    import hf_olmo  # registers the DataDecide model classes
    from transformers import AutoModelForCausalLM
    from src.acl_validation import parsing as p
    raw = gzip.decompress(packed)
    if p.fingerprint(raw) != digest:
        raise ValueError("Input mismatch")
    rows = list(map(json.loads, raw.splitlines()))
    torch.backends.cuda.matmul.allow_tf32 = False
    timing, results, arrays = {}, {}, {}
    for arm, rev in p.REVISIONS[size].items():
        start = time.monotonic()
        model, info = AutoModelForCausalLM.from_pretrained(
            p.repository(size, arm), revision=rev, torch_dtype=torch.float32,
            use_safetensors=True, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(str(info))
        model.eval().to("cuda")
        torch.cuda.synchronize()
        loaded = time.monotonic()
        results[arm] = []
        if pilot:
            # Discard states and return only performance data.
            extract(model, rows[:256] + rows[1200:1968], batch)
        else:
            for i, seed in enumerate(p.SEEDS):
                part = rows[i*6000:(i+1)*6000]
                summary, pred = p.analyze_seed(part, extract(model, part, batch))
                results[arm].append(summary)
                arrays[f"{arm}_{seed}"] = pred
        torch.cuda.synchronize()
        timing[arm] = dict(load_s=loaded-start, execute_s=time.monotonic()-loaded,
                           rows=1024 if pilot else len(rows))
        del model
        torch.cuda.empty_cache()
    report = dict(size=size, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  batch=batch, pilot=pilot, seconds=timing, sha256=digest)
    buf = io.BytesIO()
    if not pilot:
        report.update(arms=results, contrasts=p.contrasts(results))
        np.savez_compressed(buf, **arrays)
    return json.dumps(report, allow_nan=False, indent=2), buf.getvalue()


LIMITS = {"pilot": 600, "full": 1800}


@app.function(gpu="L4", timeout=LIMITS["pilot"], retries=0, max_containers=1)
def benchmark(size, packed, digest, batch):
    return run_pair(size, packed, digest, True, batch)


@app.function(gpu="L4", timeout=LIMITS["full"], retries=0, max_containers=1)
def acquire(size, packed, digest, batch):
    return run_pair(size, packed, digest, False, batch)


def hashes():
    from src.acl_validation import parsing as p
    return {f.name: p.fingerprint(f.read_bytes()) for f in (Path(__file__), Path(p.__file__), Path(p.__file__).parents[1]/"beta_fine.py")}


def local_freeze(folder, tokenizer=None):
    from src.acl_validation import parsing as p
    meta = p.freeze(folder, tokenizer)
    meta.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), source=hashes())
    (Path(folder)/"manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def gate(root, sizes, stage, batch, digest, budget, hourly):
    if not all(math.isfinite(x) and x > 0 for x in (budget, hourly)) or budget > 30:
        raise ValueError("Supply a positive budget <= USD 30 and positive all-in hourly rate")
    pending = []
    for size in sizes:
        for which in (["pilot", "full"] if stage == "full" else ["pilot"]):
            path = root/f"{which}_{size}.json"
            if not path.exists():
                if which != stage:
                    raise ValueError("Complete both pilots before acquisition")
                pending.append(size)
                continue
            report = json.loads(path.read_text())
            if (report["batch"] != batch or report["sha256"] != digest or
                    report["size"] != size or report["pilot"] != (which == "pilot")
                    or report["hourly"] != hourly or report["budget"] != budget):
                raise ValueError(f"Stale result: {path}")
            if which == "pilot":
                times = report["seconds"]
                projected = sum(t["load_s"] + t["execute_s"] * 30000/t["rows"] for t in times.values())
                print(size, "estimated forward + load seconds", round(projected))
                if stage == "full" and projected * 1.5 > LIMITS["full"]:
                    raise ValueError("Insufficient time margin. Stop before acquisition.")
            else:
                from src.acl_validation.parsing import fingerprint
                if report["scores_sha256"] != fingerprint((root/f"scores_{size}.npz").read_bytes()):
                    raise ValueError("Invalid score archive")
    # Budget covers both sizes and both stages. Failed attempts require manual reconciliation.
    required = hourly * len(sizes) * sum(t+120 for t in LIMITS.values()) / 3600
    if budget < required:
        raise ValueError(f"Campaign needs USD {required:.3f} reserved at the supplied rate")
    return pending


@app.local_entrypoint()
def main(stage: str, folder: str, budget: float, hourly: float, batch: int = 32):
    from src.acl_validation import parsing as p
    if stage not in LIMITS or not 1 <= batch <= 128:
        raise ValueError("Select pilot or full with batch 1..128")
    root = Path(folder)
    manifest = json.loads((root/"manifest.json").read_text())
    packed = (root/"inputs.jsonl.gz").read_bytes()
    digest = p.fingerprint(gzip.decompress(packed))
    if digest != manifest["inputs_sha256"] or hashes() != manifest["source"]:
        raise ValueError("Changed inputs or code. Freeze a fresh directory.")
    pending = gate(root, p.REVISIONS, stage, batch, digest, budget, hourly)
    worker = benchmark if stage == "pilot" else acquire
    for size in pending:
        out = root/f"{stage}_{size}.json"
        lock = out.with_suffix(".started")
        lock.touch(exist_ok=False)
        report, scores = worker.remote(size, packed, digest, batch)
        data = json.loads(report)
        data.update(hourly=hourly, budget=budget, scores_sha256=p.fingerprint(scores))
        if scores:
            (root/f"scores_{size}.npz").write_bytes(scores)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(out)
        print(size, data["seconds"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--tokenizer")
    args = parser.parse_args()
    local_freeze(args.folder, args.tokenizer)
