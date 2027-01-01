"""Run from repository root with python -m pytest next/test_warp.py."""

import json
from types import SimpleNamespace as NS

import numpy as np
import torch

from next import warp as w


class Tok:
    def encode(self, text, add_special_tokens=False):
        return NS(ids=list(map(ord, text)))

    def decode(self, ids):
        return "".join(map(chr, ids))


class Block(torch.nn.Module):
    def forward(self, x):
        return x + 0.01 * x.cumsum(1), None


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(128, 10)
        self.proj = torch.nn.Linear(10, 128)
        self.transformer = torch.nn.Module()
        self.transformer.blocks = torch.nn.ModuleList(Block() for _ in range(16))

    def forward(self, input_ids, **kw):
        hs = [self.emb(input_ids)]
        for m in self.transformer.blocks:
            hs.append(m(hs[-1])[0])
        return NS(hidden_states=hs, logits=self.proj(hs[-1]))


def test_splits():
    a, b, c, _o, _l = w.design(Tok(), False)
    dev = w.design(Tok(), True)
    assert {r[1] for r in dev[0] + dev[1]}.isdisjoint({r[1] for r in a + b})
    values = {r[1] for r in a}
    test = {int(n[:-1]) for r in c for n in r["answers"]}
    assert values.isdisjoint(test | {r[1] for r in b})
    assert values.isdisjoint({r[1] for r in w.panel(45, False)})
    assert all(sorted(r["answers"][0]) == sorted(r["answers"][1]) for r in c)
    assert test.isdisjoint(
        {int(n[:-1]) for r in w.design(Tok(), True)[2] for n in r["answers"]}
    )


def test_curve_sham():
    rows = w.panel(45, True)
    z = np.log10([r[1] for r in rows])
    x = np.column_stack([z, z * 0, z * 0])
    fit = np.array([1.0, 0.0, 0.0]), 0.0
    ys = []
    for dose in [-0.2, 0, 0.2]:
        d = w.edit(x, fit, dose)
        c = w.edit(x, fit, dose, 1)
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), np.linalg.norm(c, axis=1))
        np.testing.assert_allclose(c @ fit[0], 0)
        f = w.curves((x + d)[:, None], rows, fit)[0]
        ys.append(f["beta"])
        grid = np.arange(0.5, 5, 0.001)
        assert np.min(np.diff(w.warp(grid, dose))) > 0
        np.testing.assert_allclose(w.warp(np.array([1, 4]), dose), [1, 4])
    assert ys[0] > ys[1] > ys[2] and abs(ys[1] - 1) < 1e-4


def test_end_to_end():
    torch.manual_seed(55)
    torch.set_num_threads(1)
    model = torch.nn.Module()
    model.model = Core()
    model.eval()
    r = {"text": "12=", "answers": ["12", "34"]}
    s = w.infer(model, Tok(), [r], scores=True)
    for j, a in enumerate(r["answers"]):
        x = torch.tensor([w.ids(Tok(), r["text"] + a)])
        y = model.model(x).logits.log_softmax(-1)
        np.testing.assert_allclose(
            s[0, j], sum(y[0, i - 1, x[0, i]].item() for i in (3, 4)), rtol=1e-5
        )
    result = {}
    w.run(model, Tok(), True, result.__setitem__)
    assert result["warp"]["status"] == "pilot_only"
    json.dumps(result, allow_nan=False)
    assert not model.model.transformer.blocks[4]._forward_hooks


def test_pair_cluster():
    d = np.array([-2, 4, -3, 5.0])
    r = w.interval(d)
    assert r["ci95"] == [1, 1] and min(r["by_role"]) < 0


def test_real_tokenizer():
    import gzip
    from pathlib import Path

    from tokenizers import Tokenizer

    tok = Tokenizer.from_str(
        gzip.decompress(
            Path(__file__).with_name("tokenizer.json.gz").read_bytes()
        ).decode()
    )
    for pilot in (True, False):
        _train, _val, task, donors, letters = w.design(tok, pilot)
        assert len(task) == (12 if pilot else 112)
        for row in task + donors + letters:
            pre = w.ids(tok, row["text"])
            seq = [w.ids(tok, row["text"] + a) for a in row["answers"]]
            assert all(s[: len(pre)] == pre for s in seq)
            assert len(seq[0]) == len(seq[1])
