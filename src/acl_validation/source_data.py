"""Stage matched training arrays from pinned DataDecide token shards, without full shard downloads."""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

SEEDS = (9301, 9302, 9303, 9304, 9305)
STEPS = 8192
WIDTH = 256
SHAPES = {"base": (STEPS, 8, WIDTH), "sc": (STEPS, WIDTH), "se": (STEPS, WIDTH)}
BLOCKS = {"base": 32, "sc": 16, "se": 16}  # independent byte ranges per seed
SOURCES = {"base": "/c4/", "sc": "/starcoder/", "se": "/stackexchange/"}
REPO = "allenai/DataDecide-data-recipes"
REV = "3baf34baf5b636f0943401b5c6a2ccb7e5cf3bb9"
MAP = Path(__file__).resolve().parents[2] / "configs/datadecide_data_map.json"
MAP_SHA = "235451079200a7d9367e51253235494802487511912d0840962f0cbdbed26143"
PIN = "e1e842f6435f0cf3cc099668ad746b5b13c01cbab241b644a85c7acf59286144"
DESIGN = {"repo": REPO, "revision": REV, "map_sha256": MAP_SHA, "seeds": list(SEEDS),
          "steps": STEPS, "width": WIDTH, "blocks": BLOCKS, "version": 1}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(url, span=None):
    """Bound reads and reject ignored, truncated or mispositioned ranges."""
    headers = {"Accept-Encoding": "identity"}
    limit = 2 << 20
    if span:
        start, limit, total = span
        end = start + limit - 1
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as r:
                if span and (r.status != 206 or
                             r.headers.get("Content-Range") != f"bytes {start}-{end}/{total}"):
                    raise OSError("Invalid Content-Range")
                data = r.read(limit + 1)
                if len(data) > limit or (span and len(data) != limit):
                    raise OSError("Invalid response size")
                return data
        except (OSError, HTTPException) as exc:
            if attempt == 4:
                raise RuntimeError(f"Cannot read {url} {span}: {exc}") from exc
            time.sleep(2 ** attempt)


def catalog():
    raw = MAP.read_bytes()
    if digest(raw) != MAP_SHA:
        raise ValueError("Unexpected DataDecide map")
    recipes = json.loads(raw)["recipes"]
    full = set(recipes["dolma1_7"]["paths"])
    reduced = set(recipes["dolma1_7-no-code"]["paths"])
    sources = {key: sorted(p for p in full if tag in p) for key, tag in SOURCES.items()}
    if (set(sources["sc"] + sources["se"]) != full - reduced
            or not set(sources["base"]) <= reduced):
        raise ValueError("Source membership mismatch")
    for key, paths in sources.items():
        directory = paths[0].rsplit("/", 1)[0]
        tree = json.loads(fetch(f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{directory}"))
        sizes = {x["path"]: x["size"] for x in tree if x["type"] == "file"}
        yield key, {p: sizes[p] for p in paths}


def draw(key, sizes):
    """Sample full blocks uniformly without replacement across all five seeds."""
    n = BLOCKS[key]
    length = 2 * int(np.prod(SHAPES[key])) // n
    paths = sorted(sizes)
    counts = np.array([sizes[p] // length for p in paths], dtype=np.int64)
    edges = np.cumsum(counts)
    rng = np.random.Generator(np.random.PCG64(7010 + list(SOURCES).index(key)))
    selected = rng.choice(edges[-1], size=len(SEEDS) * n, replace=False)
    for i, index in enumerate(selected):
        j = np.searchsorted(edges, index, side="right")
        path = paths[j]
        offset = int(index - edges[j] + counts[j]) * length
        yield dict(seed=SEEDS[i // n], source=key, path=path, start=offset,
                   length=length, total=sizes[path])


def read_block(row):
    data = fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{row['path']}",
                 (row["start"], row["length"], row["total"]))
    tokens = np.frombuffer(data, dtype="<u2")
    if tokens.max() >= 50280:
        raise ValueError(f"Token outside vocabulary in {row}")
    row["sha256"] = digest(data)
    return tokens.reshape(-1, WIDTH)


def shuffled(key, seed, chunks):
    x = np.concatenate(chunks)
    rng = np.random.Generator(np.random.PCG64([seed, list(SOURCES).index(key)]))
    rng.shuffle(x, axis=0)
    return x.reshape(SHAPES[key])


def verify_manifest(manifest):
    fixed = {key: manifest[key] for key in ("design", "files", "ranges")}
    if digest(json.dumps(fixed, sort_keys=True).encode()) != PIN:
        raise ValueError("Source data differ from the verified sample")


def load_seed(directory, seed):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    verify_manifest(manifest)
    if manifest["design"] != DESIGN or seed not in SEEDS:
        raise ValueError("Unexpected source design or seed")
    result = []
    for key, shape in SHAPES.items():
        name = f"{seed}_{key}.npy"
        path = root / name
        if digest(path.read_bytes()) != manifest["files"][name]:
            raise ValueError(f"Checksum mismatch for {name}")
        x = np.load(path, allow_pickle=False)
        if x.shape != shape or x.dtype != np.dtype("<u2") or x.max() >= 50280:
            raise ValueError(f"Invalid array for {name}")
        result.append(x)
    return tuple(result)


def stage(directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    final = root / "manifest.json"
    if not final.exists():
        rows = [row for key, sizes in catalog() for row in draw(key, sizes)]
        files = {}
        seen = set()
        with ThreadPoolExecutor(max_workers=6) as pool:
            for seed in SEEDS:
                for key in SHAPES:
                    batch = [r for r in rows if r["seed"] == seed and r["source"] == key]
                    chunks = list(pool.map(read_block, batch))
                    for r in batch:
                        if r["sha256"] in seen:
                            raise ValueError(f"Repeated entire source block: {r}")
                        seen.add(r["sha256"])
                    x = shuffled(key, seed, chunks)
                    path = root / f"{seed}_{key}.npy"
                    tmp = path.with_suffix(f".{os.getpid()}.npy")
                    np.save(tmp, x, allow_pickle=False)
                    files[path.name] = digest(tmp.read_bytes())
                    tmp.replace(path)
                    print(f"Staged {path.name}", flush=True)
        tmp = final.with_suffix(f".{os.getpid()}.tmp")
        manifest = dict(design=DESIGN, files=files, ranges=rows, numpy=np.__version__)
        verify_manifest(manifest)
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        tmp.replace(final)
    for seed in SEEDS:
        load_seed(root, seed)
    print("All 15 source arrays verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
