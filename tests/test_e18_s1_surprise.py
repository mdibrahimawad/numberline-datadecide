"""E18 S1: numbers are matched to the tokens that cover them, and paired by document and position."""

import numpy as np

from src import e18_s1_surprise as s1


def test_number_records_sum_the_tokens_of_each_number():
    text = "In 1998 we had 420 cats"
    # tokens: "In", " 19", "98", " we", " had", " 420", " cats"
    offsets = [(0, 2), (2, 5), (5, 7), (7, 10), (10, 14), (14, 18), (18, 23)]
    bits = np.array([1.0, 2.0, 3.0, 1.0, 1.0, 5.0, 1.0])
    recs = s1.number_records(text, offsets, bits)
    assert [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in recs] == [(0, 1998, 4, 5.0, 2, 2.0), (1, 420, 3, 5.0, 1, 5.0)]


def test_number_cut_off_by_truncation_is_dropped():
    text = "a 12 b 3456"
    offsets = [(0, 1), (1, 4), (4, 6), (6, 9)]  # tokenised part ends inside 3456
    recs = s1.number_records(text, offsets, np.ones(4))
    assert [r[1] for r in recs] == [12]


def test_paired_difference_by_document_and_position(tmp_path, monkeypatch):
    monkeypatch.setattr(s1, "OUT", tmp_path)
    for arm, bits in (("a", [1.0, 2.0, 3.0]), ("b", [2.0, 4.0, 3.5])):
        np.savez(tmp_path / f"{arm}.npz", doc=np.array([0, 0, 1]), j=np.array([0, 1, 0]), bits=np.array(bits))
    p = s1.paired("a", "b")
    assert p["n"] == 3 and abs(p["mean_diff_bits"] - (1 + 2 + 0.5) / 3) < 1e-9 and p["share_more_surprising"] == 1.0
