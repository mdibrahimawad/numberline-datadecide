"""Frozen, unfiltered matched-prefix diagnostic. No model imports at design time."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from src.beta_fine import band

REVISIONS = {
    "300M": {"no_code": "9e3fe32a5d9d28bd67ee8cc5883f501b12520238",
             "code": "4b1b42ff7c5224a077c4f5624824dd7c8bbe98d7"},
    "1B": {"no_code": "8c379d282bcac3de22c785522fe8ff38dece5f1b",
           "code": "c880c1565f57c13eab7e41d53fe3351be2ef38a9"},
}
TOKEN_SHA = "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6"
BANDS = (1, 2, 4, 5, 7, 8)
SEEDS = tuple(range(8101, 8106))
PANELS = ("ordinary", "matched")
ROWS = 50


def repository(size, arm):
    return "allenai/DataDecide-dolma1_7" + ("-no-code-" if arm == "no_code" else "-") + size


def generator(seed):
    return np.random.Generator(np.random.PCG64(seed))


def reference(seed, count=100):
    rng = generator(seed)
    for g in BANDS:
        for i in range(count):
            n = int(rng.choice(band(g)))
            prefix = "".join(f"{c} is {c}. " for c in rng.integers(0, 10001, 3))
            yield dict(seed=seed, row=i, band=g, n=n, prompt=f"{prefix}{n} is")


def trials(seed, token_count, count=ROWS):
    rng = generator(seed)
    rotate = rng.permutation(np.arange(count) % 2)
    # Each added digit and each leading digit appears floor/ceil(count/9) times.
    digits = [rng.permutation(np.arange(count) % 9 + 1) for _ in range(4)]
    for i in range(count):
        a, b = map(str, rng.integers(1000, 10000, 2))
        prefixes = [str(digits[0][i]) + str(rng.integers(10))]
        for lead in digits[1:]:
            prefixes.append(str(lead[i]) + prefixes[-1])
        ns = [int(rng.choice(band(g))) for g in BANDS]
        # Hold the sum of the two numeral token counts constant. Never resample p or n.
        lengths = list(map(token_count, prefixes))
        required = [max(lengths) + min(lengths) - k for k in lengths]
        candidates = {}
        for attempt in range(512):
            width = 2 + attempt % 6
            val = str(rng.integers(10**(width-1), 10**width))
            if val not in prefixes and val not in (a, b):
                candidates.setdefault(token_count(val), val)
            if set(required) <= candidates.keys():
                break
        else:
            raise ValueError(f"Cannot balance seed {seed} row {i}, required {required}")
        for panel in PANELS:
            for g, n in zip(BANDS, ns):
                for p, length in zip(prefixes, required):
                    demo = [a, b]
                    if panel == "matched":
                        demo[rotate[i]] = candidates[length]
                    x, y = demo
                    for sep in ",;":
                        yield dict(seed=seed, row=i, band=g, n=n, panel=panel, k=len(p), sep=sep,
                                   compensate=int(rotate[i]), prefix_tokens=token_count(p),
                                   prompt=f"{x}={x},{y}={y},{p}={p}{sep}{n}=")


def encode(tok, example):
    text = example["prompt"]
    enc = tok.encode(text, add_special_tokens=False)
    ids, offsets = enc.ids, enc.offsets
    if tok.decode(ids) != text:
        raise ValueError(f"Bad decode {text}")
    row = dict(example, ids=ids, offsets=offsets, length=len(ids))
    if "panel" in row:
        n = str(row["n"])
        j = len(text) - len(n) - 2
        sep = offsets.index((j, j+1))
        if offsets[-1] != (len(text)-1, len(text)) or tok.decode(ids[sep+1:-1]) != n:
            raise ValueError(f"Straddling token {text}")
        row.update(sep_index=sep, target_ids=ids[sep+1:-1], final_id=ids[-1])
    return row


def checked_rows(tok):
    def count(s):
        return len(tok.encode(s, add_special_tokens=False).ids)
    for seed in SEEDS:
        for shift in (100, 200):
            for row in reference(seed + shift):
                yield encode(tok, row)
        positions, targets, pairs = {}, {}, {}
        for row in trials(seed, count):
            r = encode(tok, row)
            key = (r["row"], r["band"])
            sig = (r["target_ids"], r["final_id"])
            if targets.setdefault(key, sig) != sig:
                raise ValueError(f"Target mismatch {r}")
            pos = (r["sep_index"], r["length"])
            if r["panel"] == "matched" and positions.setdefault(key, pos) != pos:
                raise ValueError(f"Position mismatch {r}")
            pair = (*key, r["panel"], r["k"])
            ids = r["ids"].copy()
            ids.pop(r["sep_index"])
            if pairs.setdefault(pair, ids) != ids:
                raise ValueError(f"Pair mismatch {r}")
            yield r


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def freeze(folder, tokenizer_path=None):
    from tokenizers import Tokenizer
    from urllib.request import urlopen
    if tokenizer_path:
        data = Path(tokenizer_path).read_bytes()
    else:
        repo = repository("300M", "no_code")
        rev = REVISIONS["300M"]["no_code"]
        with urlopen(f"https://huggingface.co/{repo}/resolve/{rev}/tokenizer.json", timeout=45) as f:
            data = f.read()
    if fingerprint(data) != TOKEN_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = Tokenizer.from_str(data.decode())
    path = Path(folder)
    path.mkdir(exist_ok=False, parents=True)
    records = []
    stats = {}
    try:
        for row in checked_rows(tok):
            records.append(json.dumps(row, separators=(",", ":")))
            if "panel" in row:
                key = f"{row['panel']}/{row['k']}/{row['prefix_tokens']}"
                stats[key] = stats.get(key, 0) + 1
    except Exception as exc:
        (path / "FAILED.txt").write_text(f"Stopped after {len(records)} rows: {exc}")
        raise
    if len(records) != 30000:
        raise ValueError("Incomplete design")
    content = "\n".join(records).encode()
    manifest = dict(rows=len(records), token_counts=stats, tokenizer_sha256=TOKEN_SHA,
                    revisions=REVISIONS, seeds=SEEDS, inputs_sha256=fingerprint(content),
                    primary="300M matched B(no_code) - B(code)", followup="1B")
    (path / "inputs.jsonl.gz").write_bytes(gzip.compress(content, compresslevel=3, mtime=0))
    return manifest


def probe(train, y, test):
    from sklearn.linear_model import RidgeCV
    mu, sd = train.mean(0), train.std(0) + 1e-6
    ridge = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit((train-mu)/sd, y)
    return ridge.predict((test-mu)/sd), float(ridge.alpha_)


def calibration(pred, truth):
    corr = np.corrcoef(pred, truth)[0, 1]
    if not np.isfinite(corr):
        raise ValueError("Degenerate probe")
    return dict(corr_squared=float(corr**2), r_squared=float(1 - np.sum((pred-truth)**2) / np.sum((truth-truth.mean())**2)),
                slope=float(np.polyfit(truth, pred, 1)[0]),
                rmse=float(np.sqrt(np.mean((truth-pred)**2))), bias=float(np.mean(pred-truth)))


def components(scores):
    """Scores end with [six bands, four prefix widths, two separators]."""
    means = scores.reshape(*scores.shape[:-3], 3, 2, 4, 2).mean(-3)
    changes = means[..., 0] - means[..., 1]
    d = changes[..., 1, :] - .5*(changes[..., 0, :] + changes[..., 2, :])
    j = -np.diff(d, axis=-1)
    b = j[..., 1] - .5*(j[..., 0]+j[..., 2])
    return dict(R=means, D=d, J=j, B=b, H=j[..., 1])


def interval(x):
    x = np.asarray(x)
    if x.shape != (5,) or not np.isfinite(x).all():
        raise ValueError("Five complete paired seeds required")
    half = 2.7764451052*x.std(ddof=1)/np.sqrt(5)
    return dict(seeds=x.tolist(), mean=x.mean(), median=np.median(x), range=[x.min(), x.max()],
                leave_one_out=((x.sum()-x)/4).tolist(), ci95=[x.mean()-half, x.mean()+half])


def contrasts(arms):
    out = {}
    for panel in PANELS:
        no, yes = (np.array([s[panel]["R"] for s in arms[a]]) for a in ("no_code", "code"))
        # R is already averaged over bands within each target length.
        x, y = (components(z.repeat(2, axis=1)) for z in (no, yes))
        change = (no-yes)[..., 0] - (no-yes)[..., 1]
        parts = (change[:, :, 1]-change[:, :, 2]) * np.array([-.5, 1., -.5])
        np.testing.assert_allclose(parts.sum(1), x["H"]-y["H"], atol=1e-10)
        low, mid, high = parts.mean(0)
        out[panel] = dict(T_by_length=parts.tolist(),
                          middle_dominates=bool(mid > abs(low)+abs(high)),
                          B_difference=interval(x["B"]-y["B"]), T=interval(x["H"]-y["H"]),
                          B_no_code=interval(x["B"]), B_code=interval(y["B"]))
    return out


def analyze_seed(records, hidden):
    """Input order is train, validation, then row/panel/band/width/separator."""
    truth = np.log10([r["n"] for r in records])
    layers = []
    for states in hidden:
        pred, alpha = probe(states[:600], truth[:600], states[600:])
        layers.append((pred, alpha))
    predictions = np.stack([v for v, _ in layers])
    yhat = predictions.mean(0)
    y = truth[600:]
    res = dict(seed=records[-1]["seed"], penalties=[a for _, a in layers],
               validation=calibration(yhat[:600], y[:600]),
               validation_layers=[calibration(p[:600], y[:600]) for p in predictions],
               validation_bands=[calibration(yhat[i:i+100], y[i:i+100]) for i in range(0,600,100)])
    def grid(x):
        return x[600:].reshape(ROWS, 2, 6, 4, 2)
    for i, panel in enumerate(PANELS):
        p, t = grid(yhat)[:, i], grid(y)[:, i]
        measures = components((p-t).mean(0))
        raw = components(p.mean(0))
        np.testing.assert_allclose(measures["D"], raw["D"], atol=1e-9)
        res[panel] = {k: v.tolist() for k, v in measures.items()}
        res[panel]["mean_scores"] = p.mean(0).tolist()
        res[panel]["transfer"] = calibration(p.ravel(), t.ravel())
        res[panel]["by_length"] = [calibration(a.ravel(), b.ravel()) for a, b in zip(
            np.split(p, 3, axis=1), np.split(t, 3, axis=1))]
    return res, predictions
