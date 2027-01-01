from types import SimpleNamespace

import pytest
import torch

from next import ordering as o
from next import worker as w


def test_design():
    tok = w.tokenizer()
    panels = [list(o.design(p)) for p in (True, False)]
    assert [len(d) for d in panels] == [96, 4608]
    assert not {v for r in panels[0] for v in r["pair"]} & {
        v for r in panels[1] for v in r["pair"]
    }
    for rows in panels:
        for r in rows:
            n, options = o.encode(tok, r)
            for v, seq in zip(r["pair"], options):
                assert tok.decode(seq[n:]).strip() == str(v)
                assert tok.decode(seq).endswith("\n")


def test_gate():
    rows = list(o.design(False))
    for r in rows:
        r.update(mass=0.9, win=int(r["style"] != "joined"))
    a = o.summarize(rows, False)
    assert all(
        d["delta"] == 1 and d["positive"] == 192 and d["adjusted_sign_p"] < 0.05
        for d in a.values()
    )
    for r in rows:
        r["win"] = 0
    assert all(
        not d["eligible"] and "delta" not in d
        for d in o.summarize(rows, False).values()
    )


def test_score():
    class Mock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, use_cache):
            x = torch.zeros(*input_ids.shape, 50280)
            x.scatter_(-1, ((input_ids + 1) % 50280).unsqueeze(-1), 4)
            return SimpleNamespace(logits=x)

    tok = w.tokenizer()
    row = next(o.design(True))
    model = Mock()
    o.score(model, tok, [row])
    for i, s in enumerate(row["input_ids"]):
        x = torch.tensor([s])
        y = model(x, False).logits.log_softmax(-1)
        assert row["lp"][i] == pytest.approx(
            sum(float(y[0, j - 1, s[j]]) for j in range(row["start"], len(s)))
        )


def test_integrity(tmp_path):
    assert not w.complete(tmp_path, {})
    p = tmp_path / "one.json"
    w.atomic(p, {"x": 1})
    w.atomic(tmp_path / "done.json", dict(identity={}, files={p.name: w.sha(p)}))
    assert w.complete(tmp_path, {})
    p.write_text("null")
    with pytest.raises(ValueError):
        w.complete(tmp_path, {})
    with pytest.raises(ValueError):
        w.atomic(p, dict(x=float("nan")))
