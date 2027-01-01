"""Pilot first. One checkpoint in memory. No hosting or billing API."""

import argparse
import gc
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from next import mechanism, ordering, warp

HERE = Path(__file__).resolve().parent
REVS = {
    "300M_no_code": "9e3fe32a5d9d28bd67ee8cc5883f501b12520238",
    "300M_code": "4b1b42ff7c5224a077c4f5624824dd7c8bbe98d7",
    "1B_no_code": "8c379d282bcac3de22c785522fe8ff38dece5f1b",
    "1B_code": "c880c1565f57c13eab7e41d53fe3351be2ef38a9",
}
TOKEN = "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6"
STUDIES = dict(warp=warp, mechanism=mechanism, ordering=ordering)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tokenizer():
    b = gzip.decompress((HERE / "tokenizer.json.gz").read_bytes())
    if hashlib.sha256(b).hexdigest() != TOKEN:
        raise ValueError("wrong tokenizer")
    return Tokenizer.from_str(b.decode())


def load(key, device, local=None):
    import hf_olmo  # noqa: F401 - registers the historical architecture
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    repo = (
        "allenai/DataDecide-dolma1_7-"
        + ("no-code-" if "no_code" in key else "")
        + key.split("_")[0]
    )
    root = Path(
        local
        or snapshot_download(
            repo,
            revision=REVS[key],
            allow_patterns=[
                "config.json",
                "model*.safetensors",
                "model.safetensors.index.json",
                "tokenizer.json",
            ],
        )
    )
    if not local and (root.name != REVS[key] or sha(root / "tokenizer.json") != TOKEN):
        raise ValueError("revision/tokenizer mismatch")
    hashes = {
        p.name: sha(p)
        for p in sorted(root.iterdir())
        if p.is_file() and p.suffix in [".json", ".safetensors"]
    }
    if [v for k, v in hashes.items() if k.endswith(".safetensors")] != json.loads(
        (HERE / "weights.json").read_text()
    )[key]:
        raise ValueError("checkpoint hash mismatch")
    model, info = AutoModelForCausalLM.from_pretrained(
        str(root),
        trust_remote_code=False,
        local_files_only=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
        output_loading_info=True,
    )
    for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]:
        if info[k]:
            raise ValueError((k, info[k]))
    if len(model.model.transformer.blocks) != 16:
        raise ValueError("architecture")
    return model.eval().to(device), dict(repo=repo, revision=REVS[key], files=hashes)


def atomic(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))

    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, default=convert, sort_keys=True))
    os.replace(temp, path)


def complete(folder, identity):
    p = folder / "done.json"
    if not p.exists():
        return False
    record = json.loads(p.read_text())
    if (
        record["identity"] != identity
        or not record["files"]
        or any(sha(folder / k) != v for k, v in record["files"].items())
    ):
        raise ValueError("mismatched completion record " + str(folder))
    return True


def main():
    a = argparse.ArgumentParser()
    a.add_argument("phase", choices=["pilot", "full"])
    a.add_argument("out", type=Path)
    args = a.parse_args()
    if sys.version_info[:2] != (3, 12) or not torch.cuda.is_available():
        raise RuntimeError("requires Python 3.12 and CUDA")
    device = torch.cuda.get_device_properties(0)
    if device.total_memory < 22 * 2**30:
        raise RuntimeError("expected 24GB GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(2701)
    tok = tokenizer()
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    ident = dict(
        code=sha(HERE.parent / "SHA256SUMS"),
        tokenizer=TOKEN,
        packages=freeze,
        python=platform.python_version(),
        cuda=torch.version.cuda,
        gpu=device.name,
    )
    for key, revision in REVS.items():
        folder = args.out / args.phase / key

        def identity(name):
            return dict(**ident, key=key, revision=revision, study=name)

        if args.phase == "full":
            for k in REVS:
                for s in STUDIES:
                    if not complete(
                        args.out / "pilot" / k / s,
                        dict(**ident, key=k, revision=REVS[k], study=s, phase="pilot"),
                    ):
                        raise ValueError("complete the four pilots first")
        remaining = [
            s
            for s in STUDIES
            if not complete(folder / s, dict(**identity(s), phase=args.phase))
        ]
        if not remaining:
            continue
        print("loading", key, flush=True)
        model, meta = load(key, "cuda")
        for s in remaining:
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            target = folder / s
            target.mkdir(exist_ok=True, parents=True)
            files = {}

            def save(name, record):
                path = target / (name + ".json")
                atomic(path, record)
                files[path.name] = sha(path)

            print(key, s, "started", flush=True)
            STUDIES[s].run(model, tok, args.phase == "pilot", save)
            torch.cuda.synchronize()
            if not files:
                raise RuntimeError("missing outputs")
            seconds = time.monotonic() - start
            atomic(
                target / "done.json",
                dict(
                    identity=dict(**identity(s), phase=args.phase),
                    model=meta,
                    seconds=seconds,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    files=files,
                ),
            )
            print(key, s, round(seconds, 2), "seconds", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
