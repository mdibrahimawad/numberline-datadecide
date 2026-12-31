"""Offline design freeze, then two separately gated Modal stages. See PARSING.md."""
import modal

from src.acl_validation.acquire import LIMITS, execute, local_freeze, run_pair

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.6.0", "transformers==4.49.0", "ai2-olmo==0.6.0",
                      "tokenizers==0.21.4", "numpy==1.26.4", "scipy==1.14.1",
                      "scikit-learn==1.6.1", "accelerate==1.4.0", "safetensors==0.5.3",
                      "huggingface-hub==0.29.3")
         .env({"OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
         .add_local_python_source("src"))
app = modal.App("acl-prefix-diagnostic", image=image)


@app.function(gpu="L4", timeout=LIMITS["pilot"], retries=0, max_containers=1)
def benchmark(size, packed, digest, batch):
    return run_pair(size, packed, digest, True, batch)


@app.function(gpu="L4", timeout=LIMITS["full"], retries=0, max_containers=1)
def acquire(size, packed, digest, batch):
    return run_pair(size, packed, digest, False, batch)


@app.local_entrypoint()
def main(stage: str, folder: str, budget: float, hourly: float, batch: int = 32):
    worker = benchmark if stage == "pilot" else acquire
    execute(worker.remote, stage, folder, budget, hourly, batch)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--tokenizer")
    args = parser.parse_args()
    local_freeze(args.folder, args.tokenizer)
