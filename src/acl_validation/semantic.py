"""Frozen forced-choice interpretation test for the four public checkpoints."""
import argparse
import gzip
import json
import random
from pathlib import Path

import numpy as np

from src.acl_validation.parsing import REVISIONS, TOKEN_SHA, fingerprint, repository

# Last two phrasings are the prespecified replication panel.
TEMPLATES = (
    ("One number", "Two numbers", "Raw data", "number", "greater than", "less than"),
    ("One value", "Two values", "Input data", "value", "above", "below"),
    ("One amount", "Two amounts", "Raw data", "amount", "larger than", "smaller than"),
    ("One measurement", "Two measurements", "Input data", "measurement", "above", "below"),
)
N = 64
CELLS = ("single", "pair", "neutral", "plain", "delimited")
SHAPE = (len(TEMPLATES), N, 2, 2, 2, len(CELLS))  # template, block, width, suffix, question, rendering
DIGEST = "91741e0b0ba0498ab6eb5a16bb3817d764bd460a825137c50c0f6876bba90ccc"


def question(t, cue, digits, reverse, threshold):
    return f"{t[cue]}: {digits}\nIs the last {t[3]} {t[4 + reverse]} {threshold}? Answer:"


def prompts():
    rng = random.Random(270415)
    for index, t in enumerate(TEMPLATES):
        for block in range(N):
            # Four unambiguous examples. Within each cue, both signs and both labels.
            examples = []
            for cue in (0, 1):
                for rev in (0, 1):
                    high = bool((cue + block) % 2)
                    y = rng.randint(700, 999) if high else rng.randint(100, 399)
                    x = rng.randint(1, 9)
                    digits = f"{x}; {y}" if cue else f"{x}{y}"
                    threshold = (0 if cue else 1000*x) + rng.randint(400, 699)
                    examples.append(question(t, cue, digits, rev, threshold) +
                                    (" Yes" if high != rev else " No"))
            rng.shuffle(examples)
            prefix = "\n\n".join(examples) + "\n\n"
            x = rng.randint(1, 9)
            low, middle, high = sorted(rng.sample(range(100, 1000), 3))
            for width, threshold in enumerate((middle, x*1000 + middle)):
                for side, y in enumerate((low, high)):
                    for rev in (0, 1):
                        for j, digits in enumerate((f"{x},{y}",)*3 + (f"{x}{y}", f"{x}; {y}")):
                            cue = (0, 1, 2, 0, 1)[j]
                            yield dict(template=index, block=block, width=width+3, high=side,
                                       reverse=rev, cell=CELLS[j], x=x, y=y, threshold=threshold,
                                       prompt=prefix + question(t, cue, digits, rev, threshold))


def freeze(tokenizer_path, target):
    from tokenizers import Tokenizer
    data = Path(tokenizer_path).read_bytes()
    if fingerprint(data) != TOKEN_SHA:
        raise ValueError("Tokenizer mismatch")
    tok = Tokenizer.from_str(data.decode())
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids
    out = []
    for i, row in enumerate(prompts()):
        text = row["prompt"]
        ids = encode(text)
        if tok.decode(ids) != text:
            raise ValueError("Bad decode")
        labels = []
        for answer in (" Yes", " No"):
            full = encode(text + answer)
            if full[:-1] != ids:
                raise ValueError("Label boundary")
            labels.append(full[-1])
        if i % len(CELLS) < 3:
            suffix = text[text.rindex(": ", 0, text.rindex("Answer:")):]
            tail = encode(suffix)
            sig = (len(ids), tail)
            if row["cell"] == "single":
                reference = sig
            if ids[-len(tail):] != tail or reference != sig:
                raise ValueError("Mismatched suffix or token position")
        out.append(json.dumps(dict(row, ids=ids, labels=labels), separators=(",", ":")))
    raw = "\n".join(out).encode()
    print("Frozen", len(out), fingerprint(raw))
    Path(target).write_bytes(gzip.compress(raw, mtime=0))


def load():
    raw = gzip.decompress(Path("inputs.jsonl.gz").read_bytes())
    if fingerprint(raw) != DIGEST:
        raise ValueError("Changed design")
    rows = list(map(json.loads, raw.splitlines()))
    if len(rows) != np.prod(SHAPE) or len({tuple(r["labels"]) for r in rows}) != 1:
        raise ValueError("Incomplete design or inconsistent labels")
    return rows


def score(model, rows, batch=16):
    import torch
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(len(r["ids"]), []).append(i)
    results = np.full((len(rows), 2), np.nan, dtype=np.float32)
    labels = rows[0]["labels"]
    with torch.inference_mode():
        for indices in groups.values():
            for start in range(0, len(indices), batch):
                ix = indices[start:start+batch]
                x = torch.tensor([rows[i]["ids"] for i in ix], device=next(model.parameters()).device)
                logits = model(input_ids=x, use_cache=False).logits[:, -1, :].float()
                results[ix] = torch.log_softmax(logits, -1)[:, labels].cpu().numpy()
    if not np.isfinite(results).all():
        raise ValueError("Nonfinite scores")
    return results


def run(size):
    import torch
    import transformers
    import hf_olmo  # noqa: F401
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = load()
    for arm, rev in REVISIONS[size].items():
        print(size, arm, rev, torch.cuda.get_device_name())
        model, info = transformers.AutoModelForCausalLM.from_pretrained(
            repository(size, arm), revision=rev, torch_dtype=torch.float32,
            use_safetensors=True, output_loading_info=True, local_files_only=True)
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(str(info))
        scores = score(model.eval().to("cuda"), rows)
        np.save(f"scores_{size}_{arm}.npy", scores)
        del model
        torch.cuda.empty_cache()
        print("Saved", size, arm, len(scores))


def effects(scores):
    if scores.shape != (np.prod(SHAPE), 2) or not np.isfinite(scores).all():
        raise ValueError("Scores shape or validity")
    # Convert Yes vs No log odds to evidence of 'greater' under either direction.
    greater = (scores[:, 0] - scores[:, 1]).astype(float).reshape(SHAPE)
    greater[..., 1, :] *= -1
    switch = np.stack((greater[:, :, 0, 0], greater[:, :, 1, 1]), axis=2)
    stable = np.stack((greater[:, :, 0, 1], greater[:, :, 1, 0]), axis=2)
    # Quantity answer on switch items is always greater, list answer always smaller.
    diff = (switch[..., 0] - switch[..., 1]) - (stable[..., 0] - stable[..., 1])
    neutral = np.sign(switch[..., 2])
    return greater, switch, stable, diff, neutral


def interval(values):
    # Independent prompt blocks nested in fixed templates. No checkpoint uncertainty.
    values = np.asarray(values).reshape(len(TEMPLATES), N, -1).mean(axis=-1)
    rng = np.random.default_rng(381)
    resampled = rng.integers(N, size=(4000, len(TEMPLATES), N))
    draws = values[np.arange(len(TEMPLATES))[None, :, None], resampled].mean(axis=(1, 2))
    return [float(values.mean()), *np.quantile(draws, [.025, .975]).tolist()]


def report(scores):
    greater, switch, stable, diff, neutral = effects(scores)
    reports = {}
    for panel, indices in [('main', slice(0, 2)), ('replication', slice(2, 4)),
                           *((str(i), slice(i, i+1)) for i in range(4))]:
        z, s, a, d = (v[indices] for v in (greater, switch, stable, diff))
        checks = {}
        # Hold threshold width fixed. Neither cue nor width predicts the answer.
        for name, cell, width in [('plain', 3, 1), ('delimited', 4, 0),
                                  ('joined_single', 0, 1), ('joined_pair', 1, 0)]:
            vals = z[:, :, width, :, :, cell]
            checks[name] = float(((vals * np.array([-1, 1])[None, None, :, None]) > 0).mean())
        for name, cell in [('stable_single', 0), ('stable_pair', 1)]:
            checks[name] = float(((a[..., cell] * np.array([1, -1])[None, None, :, None]) > 0).mean())
        reports[panel] = dict(
            checks=checks, cue_adjusted=float(d.mean()), by_width=d.mean(axis=(0,1,3)).tolist(),
            by_question=d.mean(axis=(0,1,2)).tolist(),
            switch_gap=float((s[..., 0]-s[..., 1]).mean()),
            stable_gap=float((a[..., 0]-a[..., 1]).mean()),
            switch_both_correct=float(((s[..., 0] > 0) & (s[..., 1] < 0)).mean()),
            neutral_quantity_rate=float((neutral[indices].mean()+1)/2))
    ci = interval(diff)
    controls = all(min(reports[p]["checks"].values()) >= .60 for p in ("main", "replication"))
    consistent = all(min(reports[p]["by_width"] + reports[p]["by_question"]) > 0 and
                     reports[p]["switch_both_correct"] > .5 for p in ("main", "replication"))
    return dict(controls_pass=controls, passes=bool(controls and consistent and ci[1] > 0),
                panels=reports, adjusted_ci=ci, neutral_quantity_ci=interval((neutral+1)/2),
                mean_answer_mass=float(np.exp(scores).sum(axis=1).mean()))


def summarize():
    load()
    out = dict(digest=DIGEST, revisions=REVISIONS, checkpoints={}, contrasts={})
    for size in REVISIONS:
        results = {}
        for arm in REVISIONS[size]:
            path = Path(f"scores_{size}_{arm}.npy")
            scores = np.load(path, allow_pickle=False)
            results[arm] = effects(scores)
            out["checkpoints"][size+"_"+arm] = dict(report(scores), sha256=fingerprint(path.read_bytes()))
        out["contrasts"][size] = dict(
            no_code_minus_code_neutral_rate=interval((results["no_code"][4] - results["code"][4])/2),
            no_code_minus_code_adjusted=interval(results["no_code"][3] - results["code"][3]))
    Path("semantic.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=["freeze", "summarize", *REVISIONS])
    cli.add_argument("--tokenizer")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze(args.tokenizer, "inputs.jsonl.gz")
    elif args.action == "summarize":
        summarize()
    else:
        run(args.action)
