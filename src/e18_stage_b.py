"""E18 Stage B: which property of code raises β? Continued pretraining of the no-code 300M model on
equal-token arms (pre-registration: experiments/E18_code_causes/PREREG_B.md).

Start: allenai/DataDecide-dolma1_7-no-code-300M, final checkpoint, training seed default (A1: 300M is the
smallest size where removing code lowered β in 3/3 training seeds). Each run trains on TOKENS tokens:
2/3 no-code replay (dolma1_7-no-code training windows, the same for every arm) + 1/3 arm data.

    arm  name            1/3 of the tokens is ...                                   hypothesis
    0    control         more no-code text (other windows of the same recipe)       baseline
    1    code            real code (starcoder, as in dolma1_7)                       code at all
    2    code_names      code, every number literal -> a made-up name (no numbers)   H5 (not numbers)
    3    code_resample   code, every number -> a random draw of code's numbers       H2/H3 (relations)
    4    text_codemix    no-code text, every number -> a random draw of code's numbers  H1 (frequency, α)
    5    synth_ops       English sentences comparing / adding numbers                H2 (operations)
    6    synth_count     English counting, steps, lists, item i of n                  H3 (counting order)
    7    math            proof-pile-2 documents that are not code (arxiv, web math)  H8 (math)
    8    code_nospecial  code, powers of two (and 2^k - 1) -> other numbers           H6 (constants)
    9    text_shuffle    no-code text, numbers shuffled within each document          H4 (kinds / meaning)
    10   text_eq         no-code text, every number n written as name=n (e.g. x=17)   H7 ('=' format alone)

Numbers drawn for arms 3-6 come from one pool: all integer literals (0-10^6) of the code data.
For each run: robust β (standard prompt and plain-English prompt) at 0, 1/3, 2/3 and all of the tokens,
loss, and α (OLS, MLE) of the arm data and of the whole mixture.

    python -m src.e18_stage_b data  --arm 1 --seed 0        # build tokens (CPU; cached in --work)
    python -m src.e18_stage_b train --arm 1 --seed 0 --device cuda
    python -m src.e18_stage_b report
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / os.environ.get("E18B_OUT", "results/e18/b")  # E20: a fresh folder for the re-run arms
# E20: extra test prompts (e.g. eqsemi,eqcsp) measured only at the evaluation tags in E18B_EXTRA_TAGS
EXTRA_CONDS = tuple(c for c in os.environ.get("E18B_EXTRA_CONDS", "").split(",") if c)
EXTRA_TAGS = tuple(os.environ.get("E18B_EXTRA_TAGS", "t000,t100").split(","))
WORK = Path(os.environ.get("E18B_WORK", "/workspace/e18b"))
SIZE = os.environ.get("E18B_SIZE", "300M")  # E19c: "1B" continues the no-code 1B model on the same data
BASE_REPO = f"allenai/DataDecide-dolma1_7-no-code-{SIZE}"
BASE_REV = {"300M": "step45787-seed-default", "1B": "step69369-seed-default"}[SIZE]
RUN_SUFFIX = "" if SIZE == "300M" else f"_{SIZE}"
DATA_REPO = "allenai/DataDecide-data-recipes"
CODE_PREFIX = "preprocessed/starcoder/v0_decontaminated_doc_only/gpt-neox-olmo-dolma-v1_5"
MATH_PREFIX = "preprocessed/proof-pile-2/v0_decontaminated"  # folder names do not match contents: filter docs
EOS = 50279
WINDOW = 262_144
SEQ = 2048
TOKENS = 300_000_000
ARM_SHARE = 1 / 3
EVAL_FRACTIONS = (0.0, 1 / 3, 2 / 3, 1.0)
ARMS = ("control", "code", "code_names", "code_resample", "text_codemix", "synth_ops", "synth_count", "math",
        "code_nospecial", "text_shuffle", "text_eq",
        # E19 programming arms: same code, only spacing around ',' and '=' changes
        "code_commasp", "code_commajoin", "code_pretty", "code_minify",
        # E19c dose arms: commas spaced, then each comma joined with probability p
        "code_join25", "code_join50", "code_join75",
        # E19f token-identity control: commas joined, then the comma before a number -> ';'
        "code_semijoin",
        # E21: code with each file's numbers permuted within that file (cf. code_resample, which draws from all code)
        "code_shuffle")
NUM = re.compile(r"(?<![0-9A-Za-z_.])[0-9]+(?![0-9A-Za-z_])")
CODE_LINE = re.compile(r"^\s*(import |from \S+ import|def |class |#include|public |private |return\b|\}|\{|//|"
                       r"if \(|for \(|var |let |const |function\b)|[;{]\s*$")
SPECIAL = {2 ** k for k in range(3, 33)} | {2 ** k - 1 for k in range(3, 33)}


# --------------------------------------------------------------------------- #
# raw token windows
# --------------------------------------------------------------------------- #

def _tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    return Tokenizer.from_file(hf_hub_download(BASE_REPO, "tokenizer.json", revision=BASE_REV))


def _files(prefix: str) -> list[tuple[str, int]]:
    from huggingface_hub import HfApi

    cache = WORK / "files" / (prefix.replace("/", "_") + ".json")
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text())]
    fs = [(f.path, f.size) for f in HfApi().list_repo_tree(DATA_REPO, path_in_repo=prefix, repo_type="dataset",
                                                           recursive=True) if f.path.endswith(".npy")]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(fs))
    os.replace(tmp, cache)
    return fs


def sample_windows(prefix: str, n: int, seed: int) -> list[dict]:
    """n random windows of WINDOW tokens from the .npy files under prefix, files weighted by size."""
    fs = _files(prefix)
    rng = random.Random(seed)
    sizes = np.array([s // 2 for _, s in fs], float)
    out = []
    for i in rng.choices(range(len(fs)), weights=sizes, k=n):
        start = rng.randrange(0, int(sizes[i]) - WINDOW)
        out.append({"path": fs[i][0], "start": start, "length": WINDOW})
    return out


def replay_windows() -> list[dict]:
    """The no-code recipe's own training windows (E03), excluding proof-pile's algebraic-stack (code)."""
    w = json.loads((REPO / "results/corpus_alpha_datadecide/dolma1_7-no-code/windows.json").read_text())
    return [x for x in w if "algebraic-stack" not in x["path"]]


def fetch(w: dict) -> np.ndarray:
    from src.e16_sweep import _fetch

    p = WORK / "windows" / (w["path"].replace("/", "_") + f"_{w['start']}.npy")
    if p.exists():
        return np.load(p)
    a = _fetch(w)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.part")
    with open(tmp, "wb") as fh:  # atomic: parallel jobs share the window cache
        np.save(fh, a)
    os.replace(tmp, p)
    return a


def fetch_all(ws: list[dict], threads: int = 4) -> list[np.ndarray]:
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(fetch, ws))


def docs(tokens: np.ndarray) -> list[np.ndarray]:
    """Split a window on EOS; the cut pieces at both window ends are dropped (partial documents)."""
    cut = np.flatnonzero(tokens == EOS)
    return [tokens[a + 1:b] for a, b in zip(cut[:-1], cut[1:]) if b - a > 1]


# --------------------------------------------------------------------------- #
# transforms (text in, text out)
# --------------------------------------------------------------------------- #

def code_like(text: str) -> bool:
    """A document is code if >= 20 % of its non-empty lines look like code lines."""
    lines = [x for x in text.splitlines() if x.strip()]
    return bool(lines) and sum(bool(CODE_LINE.search(x)) for x in lines) >= 0.2 * len(lines)


def _name(rng: random.Random) -> str:
    return "k" + "".join(rng.choice("bcdfghjklmnpqrstvwxz") for _ in range(3))


def code_names(text: str, rng: random.Random, pool=None) -> str:
    names: dict[str, str] = {}

    def sub(m):
        if m.group(0) not in names:
            names[m.group(0)] = _name(rng)
        return names[m.group(0)]
    return NUM.sub(sub, text)


def resample(text: str, rng: random.Random, pool: np.ndarray) -> str:
    return NUM.sub(lambda m: str(int(pool[rng.randrange(len(pool))])), text)


def shuffle_within(text: str, rng: random.Random, pool=None) -> str:
    nums = [m.group(0) for m in NUM.finditer(text)]
    rng.shuffle(nums)
    it = iter(nums)
    return NUM.sub(lambda m: next(it), text)


EQ_NAMES = ("x", "n", "k", "id", "val", "num", "count", "size", "i", "v")


def text_eq(text: str, rng: random.Random, pool=None) -> str:
    """Plain text with every number written as name=number (the '=' format without any code)."""
    return NUM.sub(lambda m: f"{rng.choice(EQ_NAMES)}={m.group(0)}", text)


def no_special(text: str, rng: random.Random, pool=None) -> str:
    def sub(m):
        v = int(m.group(0))
        if v not in SPECIAL:
            return m.group(0)
        d = len(m.group(0))
        while True:
            x = rng.randrange(10 ** (d - 1) if d > 1 else 0, 10 ** d)
            if x not in SPECIAL:
                return str(x)
    return NUM.sub(sub, text)


NOUNS = ("apples", "boxes", "people", "steps", "pages", "files", "coins", "trees", "cars", "books", "points",
         "cells", "rows", "items", "lines", "birds", "stones", "tickets", "chairs", "cups")
OPS = ("{a} is larger than {b}.", "{b} is smaller than {a}.", "{a} plus {b} equals {s}.", "{a} minus {b} is {d}.",
       "If you add {b} to {a} you get {s}.", "Take {b} away from {a} and {d} are left.",
       "There were {a} {x} and then {b} more, so {s} {x} in total.", "{a} {x} is more than {b} {x}.",
       "The difference between {a} and {b} is {d}.", "Is {a} bigger than {b}? Yes, {a} is bigger.",
       "Is {b} bigger than {a}? No, {b} is smaller.", "{a} and {b} together make {s}.",
       "We had {a} {x}, gave away {b}, and kept {d}.", "{b} is less than {a}, and {a} is greater than {b}.",
       "Twice {b} is {t}.", "{a} is not equal to {b}.", "Half of {e} is {h}.",
       "Between {b} and {a} there are {g} whole numbers.")
COUNTS = ("Step {i}: check the {x}.", "Item {i} of {n}.", "Page {i} of {n}.", "{i}, {j}, {k}, {l}, {m}.",
          "Row {i} comes before row {j}.", "Count: {i}, {j}, {k}.", "Number {i} is followed by number {j}.",
          "Chapter {i}, then chapter {j}, then chapter {k}.", "Box {i} holds the {x}.",
          "Seat {i} is next to seat {j}.", "Floor {i}, floor {j}, floor {k}.", "Lap {i} of {n} is done.")


def synth(kind: str, rng: random.Random, pool: np.ndarray, n_sentences: int) -> str:
    draw = lambda: int(pool[rng.randrange(len(pool))])  # noqa: E731
    out = []
    for _ in range(n_sentences):
        x = rng.choice(NOUNS)
        if kind == "synth_ops":
            a, b = sorted((draw(), draw()), reverse=True)
            if a == b:
                a += 1
            e = 2 * rng.randrange(1, 5000)
            out.append(rng.choice(OPS).format(a=a, b=b, s=a + b, d=a - b, t=2 * b, e=e, h=e // 2,
                                              g=max(a - b - 1, 0), x=x))
        else:
            i = draw()
            n = i + rng.randrange(1, 200)
            out.append(rng.choice(COUNTS).format(i=i, j=i + 1, k=i + 2, l=i + 3, m=i + 4, n=n, x=x))
    return " ".join(out)


COMMA_TIGHT = re.compile(r",(?=[^\s])")
COMMA_SPACED = re.compile(r", +(?=[^\s])")
EQ_TIGHT = re.compile(r"(?<=[\w)\]])=(?=[\w(\[\"'])")  # a=b, not ==, <=, +=
EQ_SPACED = re.compile(r"(?<=[\w)\]]) = (?=[\w(\[\"'])")


def comma_sp(text: str, rng=None, pool=None) -> str:
    """E19: a space after every comma (f(2,4) -> f(2, 4)); nothing else changes."""
    return COMMA_TIGHT.sub(", ", text)


def comma_join(text: str, rng=None, pool=None) -> str:
    """E19: no space after commas (f(2, 4) -> f(2,4))."""
    return COMMA_SPACED.sub(",", text)


COMMA_BEFORE_NUM = re.compile(r",(?=-?[0-9])")


def semi_join(text: str, rng=None, pool=None) -> str:
    """E19f: as code_commajoin, but a comma right before a number becomes ';' (f(2,4) -> f(2;4)).
    The number tokens match code_commajoin exactly (no leading space); only the separator differs."""
    return COMMA_BEFORE_NUM.sub(";", comma_join(text))


def pretty(text: str, rng=None, pool=None) -> str:
    """E19: commas spaced and a=b -> a = b."""
    return EQ_TIGHT.sub(" = ", comma_sp(text))


def minify(text: str, rng=None, pool=None) -> str:
    """E19: commas joined and a = b -> a=b."""
    return EQ_SPACED.sub("=", comma_join(text))


def join_p(p: float):
    """E19c: commas spaced (as code_commasp), then each joined with probability p (p=0 commasp, p=1 commajoin)."""
    def f(text: str, rng, pool=None) -> str:
        return COMMA_SPACED.sub(lambda m: "," if rng.random() < p else m.group(0), comma_sp(text))
    return f


def layout_stats(tokens: np.ndarray, tok, max_tokens: int = 5_000_000) -> dict:
    """E19: per 1k numbers, how many touch a symbol, follow 'digits,' directly, or sit after '='."""
    text = tok.decode(tokens[:max_tokens].tolist(), skip_special_tokens=True)
    nums = list(NUM.finditer(text))
    n = max(len(nums), 1)
    after_digit_comma = sum(1 for m in nums if m.start() >= 2 and text[m.start() - 1] == "," and text[m.start() - 2].isdigit())
    glued = sum(1 for m in nums if m.start() >= 1 and not text[m.start() - 1].isspace())
    return {"numbers": len(nums), "per_1k_after_digit_comma": 1000 * after_digit_comma / n,
            "per_1k_glued_left": 1000 * glued / n, "comma_space_share": len(COMMA_SPACED.findall(text)) /
            max(len(COMMA_SPACED.findall(text)) + len(COMMA_TIGHT.findall(text)), 1)}


TRANSFORM = {"code_commasp": comma_sp, "code_commajoin": comma_join, "code_pretty": pretty, "code_minify": minify,
             "code_join25": join_p(0.25), "code_join50": join_p(0.5), "code_join75": join_p(0.75),
             "code_semijoin": semi_join, "code_names": code_names, "code_resample": resample, "text_codemix": resample,
             "text_shuffle": shuffle_within, "code_shuffle": shuffle_within, "code_nospecial": no_special, "text_eq": text_eq}
SOURCE = {"control": "replay", "code": "code", "code_names": "code", "code_resample": "code",
          "text_codemix": "replay", "synth_ops": None, "synth_count": None, "math": "math",
          "code_nospecial": "code", "text_shuffle": "replay", "text_eq": "replay",
          "code_commasp": "code", "code_commajoin": "code", "code_pretty": "code", "code_minify": "code",
          "code_join25": "code", "code_join50": "code", "code_join75": "code", "code_semijoin": "code", "code_shuffle": "code"}


# --------------------------------------------------------------------------- #
# build one run's token file
# --------------------------------------------------------------------------- #

def number_pool(tok) -> np.ndarray:
    """All integer literals (0..10^6) in 40 code windows (fixed seed): the code number distribution."""
    p = WORK / "code_pool.npy"
    if p.exists():
        return np.load(p)
    vals = []
    for arr in fetch_all(sample_windows(CODE_PREFIX, 40, seed=999)):
        for d in docs(arr):
            vals += [int(m.group(0)) for m in NUM.finditer(tok.decode(d.tolist(), skip_special_tokens=False))
                     if len(m.group(0)) <= 7]
    pool = np.array([v for v in vals if v <= 10 ** 6], np.int64)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.part")
    with open(tmp, "wb") as fh:
        np.save(fh, pool)
    os.replace(tmp, p)
    return pool


def _encode_docs(tok, texts: list[str]) -> np.ndarray:
    enc = tok.encode_batch(texts, add_special_tokens=False)
    return np.concatenate([np.array(e.ids + [EOS], np.uint16) for e in enc]) if enc else np.zeros(0, np.uint16)


def arm_tokens(arm: str, n_tokens: int, seed: int, tok, pool) -> np.ndarray:
    rng = random.Random(1000 * ARMS.index(arm) + seed)
    src = SOURCE[arm]
    if src is None:  # synthetic: documents of 20-60 sentences
        parts, total = [], 0
        while total < n_tokens:
            texts = [synth(arm, rng, pool, rng.randrange(20, 61)) for _ in range(256)]
            a = _encode_docs(tok, texts)
            parts.append(a)
            total += len(a)
        return np.concatenate(parts)[:n_tokens]
    n_win = math.ceil(n_tokens / WINDOW * (1.4 if arm == "math" else 1.25)) + 2
    if src == "replay":  # arm data from replay windows not used as replay (the other end of the list)
        ws = replay_windows()[::-1][:n_win]
    else:
        ws = sample_windows(CODE_PREFIX if src == "code" else MATH_PREFIX, n_win, seed=7 + seed)
    parts, total = [], 0
    for arr in fetch_all(ws):
        ds = docs(arr)
        if not ds:  # a window inside one long document has no complete document: skip it
            continue
        if arm == "math":  # proof-pile-2 documents that are not code (arxiv / web math)
            texts = [tok.decode(d.tolist(), skip_special_tokens=False) for d in ds]
            keep = [d for d, t in zip(ds, texts) if not code_like(t)]
            a = np.concatenate([np.append(d, EOS).astype(np.uint16) for d in keep]) if keep else np.zeros(0, np.uint16)
        elif arm in TRANSFORM:
            f = TRANSFORM[arm]
            texts = [f(tok.decode(d.tolist(), skip_special_tokens=False), rng, pool) for d in ds]
            a = _encode_docs(tok, texts)
        else:
            a = np.concatenate([np.append(d, EOS).astype(np.uint16) for d in ds])
        parts.append(a)
        total += len(a)
        if total >= n_tokens:
            break
    a = np.concatenate(parts)
    if len(a) < n_tokens:
        raise RuntimeError(f"{arm}: only {len(a)} tokens of {n_tokens}")
    return a[:n_tokens]


def replay_tokens(n_tokens: int) -> np.ndarray:
    parts, total = [], 0
    ws = replay_windows()
    for s in range(0, len(ws), 32):
        for arr in fetch_all(ws[s:s + 32]):
            parts.append(arr)
            total += len(arr)
        if total >= n_tokens:
            break
    return np.concatenate(parts)[:n_tokens].astype(np.uint16)


def fit_alpha_ols(vec: np.ndarray) -> float:
    """Same as modal_app.corpus_alpha_app._fit_alpha: slope of log count on log n, nonzero n = 1..10000
    (copied so the GPU pod does not need the modal package)."""
    n = np.arange(len(vec))
    k = (n >= 1) & (vec > 0)
    if k.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(n[k]), np.log(vec[k]), 1)[0])


def fit_alpha_mle(vec: np.ndarray) -> float:
    """Same as src.sampling_validation.fit_alpha_mle: MLE of a in p(n) ∝ n^a, n = 1..10000 (Newton)."""
    c = np.asarray(vec, float)[1:]
    logn = np.log(np.arange(1, len(vec), dtype=float))
    if c.sum() <= 0:
        return float("nan")
    s, a = float(c @ logn) / c.sum(), -1.0
    for _ in range(100):
        w = np.exp(a * logn - (a * logn).max())
        p = w / w.sum()
        mean = float(p @ logn)
        var = float(p @ (logn - mean) ** 2)
        a_new = float(np.clip(a + (s - mean) / var, a - 2.0, a + 2.0))
        if abs(a_new - a) < 1e-12:
            return a_new
        a = a_new
    return a


def alpha_of(tokens: np.ndarray, tok, max_tokens: int = 30_000_000) -> dict:
    vec = np.zeros(10_001)
    step = 1_000_000
    for s in range(0, min(len(tokens), max_tokens), step):
        text = tok.decode(tokens[s:s + step].tolist(), skip_special_tokens=True)
        for m in NUM.finditer(text):
            v = int(m.group(0)) if len(m.group(0)) <= 5 else 10 ** 9
            if v <= 10_000:
                vec[v] += 1
    return {"alpha_ols": fit_alpha_ols(vec), "alpha_mle": fit_alpha_mle(vec), "numbers": float(vec.sum()),
            "share_0_1": float(vec[:2].sum() / max(vec.sum(), 1)), "tokens_counted": int(min(len(tokens), max_tokens))}


def build(arm: str, seed: int, tokens: int = TOKENS) -> Path:
    """Write <WORK>/runs/<arm>_s<seed>/train.bin: shuffled SEQ-token sequences (2/3 replay, 1/3 arm)."""
    run = WORK / "runs" / f"{arm}_s{seed}"
    out = run / "train.bin"
    meta = OUT / f"data_{arm}_s{seed}.json"
    if out.exists() and meta.exists():  # complete; a bin without its json is rebuilt (windows are cached)
        return out
    run.mkdir(parents=True, exist_ok=True)
    tok = _tokenizer()
    pool = number_pool(tok)
    n_arm = int(tokens * ARM_SHARE) // SEQ * SEQ
    n_rep = (tokens - n_arm) // SEQ * SEQ
    t = time.time()
    rep = replay_tokens(n_rep)
    arm_t = arm_tokens(arm, n_arm, seed, tok, pool)
    seqs = np.concatenate([rep, arm_t]).reshape(-1, SEQ)
    np.random.default_rng(seed).shuffle(seqs)
    info = {"arm": arm, "seed": seed, "tokens": int(seqs.size), "arm_tokens": int(n_arm), "replay_tokens": int(n_rep),
            "alpha_arm": alpha_of(arm_t, tok), "alpha_mix": alpha_of(seqs.reshape(-1), tok),
            "layout_arm": layout_stats(arm_t, tok),
            "example_arm_text": tok.decode(arm_t[:400].tolist()), "seconds": time.time() - t}
    tmp = run / "train.tmp"
    seqs.tofile(tmp)
    tmp.rename(out)
    OUT.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps(info, indent=1))
    print(f"[e18b] built {arm} s{seed}: {seqs.size / 1e6:.0f}M tokens, α arm {info['alpha_arm']}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# train + evaluate
# --------------------------------------------------------------------------- #

def _eval_one(model, tokenizer, device, folder: Path, name: str, fmt: str, copy_filter: bool,
              batch: int) -> float:
    from src.beta_fine import run_model
    from src.e18_stage_a import robust_beta

    npz = folder / f"{name}.npz"
    if not npz.exists():
        payload, arrays = run_model(BASE_REPO, BASE_REV, seeds=[45, 46, 47], k=int(os.environ.get("E18B_EVAL_K", 100)),
                                    batch=batch, max_new=8, max_candidates=100, device=str(device), dtype="float32",
                                    old_layer=None, fmt=fmt, copy_filter=copy_filter,
                                    model_and_tokenizer=(model, tokenizer))
        np.savez_compressed(folder / f"{name}.tmp.npz", **arrays)
        (folder / f"{name}.json").write_text(json.dumps({"filter": payload["filter"], "copy_filter": copy_filter}))
        (folder / f"{name}.tmp.npz").rename(npz)
    return float(robust_beta(npz)["beta"])


def evaluate(model, tokenizer, device, tag: str, run_name: str, batch: int) -> dict:
    """eq and prose beta with the copy filter. Some arms (synth_ops) teach the model to stop
    copying in one format; when the copy filter keeps (almost) nothing, beta is NaN and the
    same format is also measured without the copy filter ('<fmt>_nf'), so the run never crashes."""
    model.eval()
    folder = OUT / run_name
    folder.mkdir(parents=True, exist_ok=True)
    res = {}
    for cond in ("eq", "prose") + (EXTRA_CONDS if tag in EXTRA_TAGS else ()):
        try:
            res[cond] = _eval_one(model, tokenizer, device, folder, f"{cond}_{tag}", cond, True, batch)
        except Exception as e:  # no prompt survived the copy filter
            print(f"[e18b] {run_name} {cond} {tag}: copy-filtered beta failed ({type(e).__name__}: {e})", flush=True)
            res[cond] = float("nan")
        if not np.isfinite(res[cond]):
            res[f"{cond}_nf"] = _eval_one(model, tokenizer, device, folder, f"{cond}nf_{tag}", cond, False, batch)
    model.train()
    return res


def train(arm: str, seed: int, device: str, micro: int, accum: int, lr: float, batch: int,
          tokens: int = TOKENS) -> None:
    import torch

    from src.geometry import GeometryConfig, _load_model, _resolve_device

    data = build(arm, seed, tokens)
    import fcntl

    lock = open(WORK / f"gpu_train{os.environ.get('CUDA_VISIBLE_DEVICES', '')}.lock", "w")  # one run per GPU
    print(f"[e18b] {arm}_s{seed}: waiting for the training lock", flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    seqs = np.memmap(data, dtype=np.uint16, mode="r").reshape(-1, SEQ)
    run_name = f"{arm}_s{seed}{RUN_SUFFIX}"
    log_path = OUT / run_name / "train_log.jsonl"
    (OUT / run_name).mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device)
    torch.manual_seed(seed)
    model, tokenizer = _load_model(GeometryConfig(model_name=BASE_REPO, model_revision=BASE_REV, device=device,
                                                  dtype="float32"), dev, None)
    per_step = micro * accum
    n_steps = len(seqs) // per_step
    evals = {round(f * n_steps): f for f in EVAL_FRACTIONS}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-8)
    warm = max(1, n_steps // 50)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / n_steps)))))
    model.train()
    t0 = time.time()
    summary = {"arm": arm, "seed": seed, "steps": n_steps, "tokens_per_step": per_step * SEQ, "lr": lr, "evals": {}}
    for step in range(n_steps + 1):
        if step in evals:
            tag = f"t{int(evals[step] * 100):03d}"
            summary["evals"][tag] = {"step": step, "tokens": step * per_step * SEQ,
                                     **evaluate(model, tokenizer, dev, tag, run_name, batch)}
            (OUT / run_name / "summary.json").write_text(json.dumps(summary, indent=1))
            print(f"[e18b] {run_name} {tag}: {summary['evals'][tag]}", flush=True)
            if (step > 0 and os.environ.get("E18B_SAVE", "1") == "1"  # E19: weights for patching / transplants
                    and tag in os.environ.get("E18B_SAVE_TAGS", "t033,t066,t100").split(",")):
                model.save_pretrained(WORK / "ckpt" / run_name / tag, safe_serialization=True)
        if step == n_steps:
            break
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for a in range(accum):
            i = step * per_step + a * micro
            x = torch.from_numpy(seqs[i:i + micro].astype(np.int64)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(input_ids=x).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                                     x[:, 1:].reshape(-1)) / accum
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            rate = (step + 1) * per_step * SEQ / (time.time() - t0)
            with open(log_path, "a") as fh:
                fh.write(json.dumps({"step": step, "loss": tot, "lr": sched.get_last_lr()[0], "tok_per_s": rate}) + "\n")
            print(f"[e18b] {run_name} step {step}/{n_steps} loss {tot:.3f} {rate / 1e3:.0f}k tok/s", flush=True)
    summary["seconds"] = time.time() - t0
    (OUT / run_name / "summary.json").write_text(json.dumps(summary, indent=1))


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def report() -> dict:
    runs = {}
    for p in sorted(OUT.glob("*_s*/summary.json")):
        s = json.loads(p.read_text())
        d = OUT / f"data_{s['arm']}_s{s['seed']}.json"
        runs[p.parent.name] = {**s, "data": json.loads(d.read_text()) if d.exists() else None}
    res: dict = {"runs": runs, "effects": {}}
    for arm in ARMS[1:]:
        for seed, sfx in [(s, x) for x in ("", "_1B") for s in range(5)]:
            a, c = runs.get(f"{arm}_s{seed}{sfx}"), runs.get(f"control_s{seed}{sfx}")
            if not a or not c or "t100" not in a["evals"] or "t100" not in c["evals"]:
                continue
            conds = [k for k in a["evals"]["t100"] if k in c["evals"]["t100"] and k not in ("step", "tokens")]
            e = {cond: a["evals"]["t100"][cond] - c["evals"]["t100"][cond] for cond in conds}
            if a.get("data") and c.get("data"):
                e.update({f"d_{k}": a["data"]["alpha_mix"][k] - c["data"]["alpha_mix"][k]
                          for k in ("alpha_ols", "alpha_mle")})
            res["effects"][f"{arm}_s{seed}{sfx}"] = e
    (OUT.parent / f"{OUT.name}_report.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("data", "train", "report"))
    ap.add_argument("--arm", default="control", choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=128, help="eval batch")
    ap.add_argument("--tokens", type=int, default=TOKENS)
    a = ap.parse_args(argv)
    if a.step == "data":
        build(a.arm, a.seed, a.tokens)
    elif a.step == "train":
        train(a.arm, a.seed, a.device, a.micro, a.accum, a.lr, a.batch, a.tokens)
    else:
        print(json.dumps(report()["effects"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
