"""E16 sweep: re-read the E03 windows of every recipe and count number co-occurrence and
context (src/e16_cooccurrence.py). Runs anywhere that can reach huggingface.co.

    python -m src.e16_sweep --recipes c4,dolma1_7 --windows 200 --out results/e16/pilot
    python -m src.e16_sweep --out results/e16          # all 25 recipes x 4000 windows

Batches of 100 windows are cached under --cache (resumable); the merged counts per recipe
go to <out>/counts/<recipe>.npz plus <out>/counts/<recipe>.json (tokens, timing).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
WINDOWS_ROOT = REPO / "results" / "corpus_alpha_datadecide"
BETA_DIR = REPO / "results" / "beta_fine" / "step69369-seed-default"
MODEL_REVISION = "step69369-seed-default"
HF_DATA_URL = "https://huggingface.co/datasets/allenai/DataDecide-data-recipes/resolve/main/"
BATCH = 100


def all_recipes() -> list[str]:
    return sorted(p.stem for p in BETA_DIR.glob("*.npz"))


def _vocab(model_repo: str):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    from src.e16_cooccurrence import ByteVocab

    cache = getattr(_vocab, "cache", {})
    if model_repo not in cache:
        try:
            p = hf_hub_download(model_repo, "tokenizer.json", revision=MODEL_REVISION)
        except Exception:
            p = hf_hub_download(model_repo, "tokenizer.json")
        cache[model_repo] = ByteVocab(Tokenizer.from_file(p))
        _vocab.cache = cache
    return cache[model_repo]


def _fetch(w: dict) -> np.ndarray:
    import requests

    headers = {"Range": f"bytes={w['start'] * 2}-{(w['start'] + w['length']) * 2 - 1}"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    for attempt in range(12):
        try:
            r = requests.get(HF_DATA_URL + w["path"], headers=headers, timeout=180)
            if r.status_code == 429:  # rate limited: wait as asked (or 30-300 s), then retry
                time.sleep(min(300.0, float(r.headers.get("Retry-After") or 30 * (attempt + 1))))
                continue
            r.raise_for_status()
            data = np.frombuffer(r.content, dtype=np.uint16)
            if len(data) != w["length"]:
                raise IOError(f"short read {len(data)} != {w['length']}")
            return data
        except Exception:
            if attempt == 11:
                raise
            time.sleep(min(60, 2 ** attempt))
    raise IOError(f"still rate limited after 12 tries: {w['path']}")


def run_batch(model_repo: str, windows: list[dict], path: str, threads: int) -> dict:
    """Count one batch of windows into an .npz at `path` (skipped if it exists)."""
    from src.e16_cooccurrence import count_window_e16, new_acc, to_npz_dict

    out = Path(path)
    if out.exists():
        return json.loads(out.with_suffix(".json").read_text())
    vocab = _vocab(model_repo)
    acc = new_acc()
    t0 = time.time()
    count_s = 0.0
    with ThreadPoolExecutor(threads) as pool:
        futs = {pool.submit(_fetch, w): w for w in windows}
        for f in as_completed(futs):
            t1 = time.time()
            count_window_e16(vocab, f.result(), futs[f], acc)
            count_s += time.time() - t1
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **to_npz_dict(acc))
    meta = {"windows": len(windows), "tokens": int(sum(w["length"] for w in windows)),
            "wall_s": time.time() - t0, "count_s": count_s}
    out.with_suffix(".json").write_text(json.dumps(meta))
    tmp.rename(out)
    return meta


def merge_recipe(recipe: str, n_windows: int, cache: Path, out: Path) -> dict:
    from src.e16_cooccurrence import from_npz, merge, new_acc, to_npz_dict

    acc = new_acc()
    meta = {"recipe": recipe, "windows": 0, "tokens": 0, "wall_s": 0.0, "count_s": 0.0}
    for b in range(0, n_windows, BATCH):
        p = cache / recipe / f"{n_windows}_{b:05d}.npz"
        merge(acc, from_npz(np.load(p)))
        m = json.loads(p.with_suffix(".json").read_text())
        for k in ("windows", "tokens", "wall_s", "count_s"):
            meta[k] += m[k]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{recipe}.npz", **to_npz_dict(acc))
    (out / f"{recipe}.json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipes", default="", help="comma list; default all 25")
    ap.add_argument("--windows", type=int, default=4000, help="first N of the E03 windows")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--threads", type=int, default=16, help="parallel downloads per worker")
    ap.add_argument("--cache", default=str(Path.home() / "e16_cache"))
    ap.add_argument("--out", default="results/e16")
    a = ap.parse_args(argv)

    recipes = [r for r in a.recipes.split(",") if r] or all_recipes()
    cache, out = Path(a.cache), Path(a.out) / "counts"
    jobs = []
    for r in recipes:
        windows = json.loads((WINDOWS_ROOT / r / "windows.json").read_text())[:a.windows]
        repo = json.loads((WINDOWS_ROOT / r / "summary.json").read_text())["model_repo"]
        (cache / r).mkdir(parents=True, exist_ok=True)
        for b in range(0, len(windows), BATCH):
            jobs.append((r, repo, windows[b:b + BATCH], str(cache / r / f"{a.windows}_{b:05d}.npz")))
    print(f"[e16] {len(recipes)} recipes, {len(jobs)} batches, {a.workers} workers x {a.threads} downloads",
          flush=True)
    t0, done, toks = time.time(), 0, 0
    with ProcessPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run_batch, repo, ws, p, a.threads) for _, repo, ws, p in jobs]
        for f in as_completed(futs):
            m = f.result()
            done += 1
            toks += m["tokens"]
            if done % 10 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[e16] {done}/{len(jobs)} batches  {toks / 1e9:.2f}B tok  {el / 60:.1f} min  "
                      f"eta {(len(jobs) - done) * el / done / 60:.0f} min", flush=True)
    for r in recipes:
        m = merge_recipe(r, a.windows, cache, out)
        print(f"[e16] {r:35s} {m['tokens'] / 1e9:.2f}B tokens  count {m['count_s']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
