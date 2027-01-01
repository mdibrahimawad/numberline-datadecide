import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tokenizers import Tokenizer

from next import mechanism as m


def tokenizer():
    with gzip.open(Path(__file__).with_name("tokenizer.json.gz"), "rt") as f:
        return Tokenizer.from_str(f.read())


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_out = torch.nn.Linear(8, 8)
        self.ff_out = torch.nn.Linear(8, 8)

    def forward(self, x):
        x = x + self.attn_out(x.cumsum(1) * 0.08)
        return x + self.ff_out(x.tanh()), None


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(128, 8)
        self.transformer = torch.nn.Module()
        self.transformer.blocks = torch.nn.ModuleList([Block() for _ in range(4)])
        self.head = torch.nn.Linear(8, 128)

    def forward(self, input_ids, **kwargs):
        h = self.emb(input_ids)
        for layer in self.transformer.blocks:
            h = layer(h)[0]
        return SimpleNamespace(logits=self.head(h))


class Char:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, text)))


def test_frozen():
    t = tokenizer()
    rows = m.design(t, True) + m.design(t, False)
    assert {r["n"] + k for r in rows[:12] for k in (0, 1)}.isdisjoint(
        {r["n"] + k for r in rows[12:] for k in (0, 1)}
    )
    assert len(rows) == len(set(r["n"] for r in rows)) == 132
    for r in rows:
        assert [j for j, (a, b) in enumerate(zip(*r["ids"][:2])) if a != b] == [
            r["pos"]
        ]
        assert r["ids"][0][-r["width"] - 1 : -1] == r["ids"][1][-r["width"] - 1 : -1]


def test_sham():
    x = torch.randn((100, 6))
    z = m.orthogonal(x, 7)
    torch.testing.assert_close(x.norm(dim=1), z.norm(dim=1))
    torch.testing.assert_close((z * x).sum(1), torch.zeros(100), atol=1e-5, rtol=0)
    assert not m.orthogonal(x * 0, 1).any()


def test_model():
    torch.manual_seed(400)
    torch.set_num_threads(1)
    model = torch.nn.Module()
    model.model = Core()
    model.eval()
    result = {}
    m.run(model, Char(), True, result.__setitem__)
    json.dumps(result, allow_nan=False)
    out = result["mechanism"]
    assert len(out["routes"]) == 3
    r = out["items"][0]
    x = torch.tensor([r["ids"][0] + r["tails"][0][0]])
    lp = model.model(x).logits.log_softmax(-1)
    expected = sum(
        lp[0, k - 1, x[0, k]].item() for k in range(len(r["ids"][0]), x.size(1))
    )
    np.testing.assert_allclose(expected, out["base"][0][0][0], rtol=1e-5)
    assert not any(b._forward_hooks for b in model.modules())
    raw = out["routes"]["residual"]["numbers"]
    assert np.max(np.abs(np.subtract(raw["clean"], raw["swap"]))) > 1e-6
    assert np.max(np.abs(np.subtract(raw["restore"], raw["swap"]))) > 1e-6


def test_gate_and_sign():
    lp = np.broadcast_to([[-1.0, -4.0], [-4.0, -1.0]], (24, 2, 2))
    assert m.controls(lp, lp)["eligible"]
    assert not m.controls(lp, lp - 20)["eligible"]
    scores = dict(
        clean=lp,
        swap=lp[:, ::-1],
        inject=lp[:, ::-1],
        orthogonal=lp[:, ::-1],
        earlier=lp[:, ::-1],
        restore=lp,
    )
    letters = {"clean": np.abs(lp) * -1}
    assert not m.analyze(scores, letters)["passed"]
    letters = {"clean": np.repeat(lp[:, :1, :], 2, axis=1)}
    assert m.analyze(scores, letters)["passed"]
    scores["restore"] = scores["orthogonal"]
    assert not m.analyze(scores, letters)["passed"]
