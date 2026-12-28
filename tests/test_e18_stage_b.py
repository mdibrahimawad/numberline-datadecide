"""E18 Stage B data transforms (no network)."""
import random

import numpy as np

from src import e18_stage_b as b

CODE = "for i in range(10):\n    x[i] = 255 + 3.5 * i  # year 2024\nsize = 1024\nv2 = a1\n"


def test_code_names_removes_all_numbers_consistently():
    out = b.code_names("x = 7; y = 7; z = 8", random.Random(0))
    assert not any(ch.isdigit() for ch in out)
    names = [p.split("=")[1].strip() for p in out.split(";")]
    assert names[0] == names[1] != names[2]
    assert "v2 = a1" in b.code_names(CODE, random.Random(0))  # identifiers untouched


def test_resample_uses_pool_and_keeps_structure():
    out = b.resample(CODE, random.Random(0), np.array([42]))
    assert out.count("42") == len(b.NUM.findall(CODE)) and "range(" in out


def test_shuffle_keeps_the_multiset():
    out = b.shuffle_within(CODE, random.Random(1))
    assert sorted(b.NUM.findall(out)) == sorted(b.NUM.findall(CODE))


def test_no_special_replaces_only_powers_of_two():
    out = b.no_special(CODE, random.Random(0))
    nums = [int(x) for x in b.NUM.findall(out)]
    assert 255 not in nums and 1024 not in nums and 10 in nums and 2024 in nums
    assert all(len(x) == len(y) for x, y in zip(b.NUM.findall(out), b.NUM.findall(CODE)))


def test_synth_sentences_are_correct():
    rng = random.Random(3)
    text = b.synth("synth_ops", rng, np.array([5, 17, 300]), 200)
    for s in text.split(". "):
        if " plus " in s and " equals " in s:
            a, rest = s.split(" plus ")
            x, y = rest.split(" equals ")
            assert int(a) + int(x) == int(y.rstrip("."))


def test_code_like():
    assert b.code_like("import os\nimport sys\ndef f():\n    return 1\n")
    assert not b.code_like("The cat sat on the mat.\nIt was 3 pm.\n")


def test_docs_drops_partial_ends():
    t = np.array([5, 6, b.EOS, 7, 8, b.EOS, 9, b.EOS, 10], np.uint16)
    assert [d.tolist() for d in b.docs(t)] == [[7, 8], [9]]


def test_window_without_complete_document_is_skipped(monkeypatch):
    long_doc = np.full(b.WINDOW, 7, np.uint16)  # no EOS: one document longer than the window
    good = np.tile(np.array([b.EOS, 5, 6, 8], np.uint16), b.WINDOW // 4)
    monkeypatch.setattr(b, "sample_windows", lambda prefix, n, seed: [{}] * n)
    monkeypatch.setattr(b, "fetch_all", lambda ws: [long_doc, good])
    out = b.arm_tokens("code", 1000, 0, tok=None, pool=None)
    assert len(out) == 1000 and b.EOS in out


def test_text_eq_writes_numbers_after_equals():
    out = b.text_eq("We had 12 cats in 2020.", random.Random(0))
    assert "=12 " in out and "=2020." in out and out.count("=") == 2


def test_evaluate_falls_back_when_copy_filter_keeps_nothing(monkeypatch, tmp_path):
    import math

    from src import e18_stage_b as b

    calls = []

    def fake(model, tok, dev, folder, name, fmt, copy_filter, batch):
        calls.append((name, copy_filter))
        if fmt == "prose" and copy_filter:
            raise AttributeError("'NoneType' object has no attribute 'shape'")
        return 0.5

    class M:
        def eval(self): pass
        def train(self): pass

    monkeypatch.setattr(b, "_eval_one", fake)
    monkeypatch.setattr(b, "OUT", tmp_path)
    res = b.evaluate(M(), None, "cpu", "t066", "x_s0", 8)
    assert res["eq"] == 0.5 and "eq_nf" not in res
    assert math.isnan(res["prose"]) and res["prose_nf"] == 0.5
    assert ("pronenf_t066", False) not in calls and ("prosenf_t066", False) in calls
