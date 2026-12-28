"""Offline tests for E16 (no network): context rules, pair window, binning, metrics,
planted PMI lines, robust beta target, and that the test battery finds a planted effect."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import e16_analysis as A  # noqa: E402
from src import e16_cooccurrence as C  # noqa: E402


def ctx(text: str) -> list[str]:
    b = text.encode()
    return [C.CONTEXTS[C.classify(b, *m.span(), int(m.group()))] for m in C.NUM_RE.finditer(b)]


def test_contexts():
    assert ctx("on 2020-05-01 we") == ["date"] * 3
    assert ctx("x = a[3] + b") == ["index"]
    assert ctx("s[1:4]") == ["index", "index"]
    assert ctx("if n > 10:") == ["comparison"]
    assert ctx("<td>5</td>") == ["plain"]
    assert ctx("more than 50 people") == ["comparison"]
    assert ctx("y = x + 1") == ["arithmetic"]
    assert ctx("n - 1") == ["arithmetic"]
    assert ctx("Timeout: -1,") == ["plain"]
    assert ctx("for i in range(10):") == ["range"]
    assert ctx("pages 10-20") == ["range", "range"]
    assert ctx("in 1998 the") == ["year"]
    assert ctx("costs $25 now") == ["money_unit"]
    assert ctx("about 30% of") == ["money_unit"]
    assert ctx("var_$55 = 1") == ["plain", "plain"]
    assert ctx("version 1.2.3") == ["plain"] * 3
    assert ctx("12th x3 3x") == []  # touching letters: not numbers (as in the alpha regex)


def test_bins():
    v = np.array([0, 1, 9, 10, 99, 100, 999, 1000, 9999, 10000])
    m = C.fine_bin(v)
    assert m[0] == C.ZERO_BIN and m[1] == 0 and m[3] == 24 and m[5] == 48 and m[-1] == 96
    assert m[2] == 22 and m[4] == 47 and m[8] == 95
    # coarse bin k has centre 10^(k/3): 10 -> 3, 21 -> 4, 100 -> 6, 10000 -> 12
    for val, k in [(10, 3), (21, 4), (46, 5), (100, 6), (10000, 12), (1, 0)]:
        assert C.coarse_from_fine(int(C.fine_bin(np.array([val]))[0])) == k


def test_pairs_window():
    acc = C.new_acc()["text"]
    v = np.array([5, 50, 500, 7])
    tok = np.array([0, 10, 20, 41])  # 5-50, 50-500, 5-500 (gap 20) pair; 7 is alone
    C.add_pairs(acc, v, tok, C.fine_bin(v))
    assert acc["pairs"].sum() == 2 * 3
    assert acc["delta"].sum() == 3
    d = np.repeat(np.arange(C.N_DELTA), acc["delta"]) * C.DELTA_STEP
    assert np.allclose(d, [1.0, 1.0, 2.0])
    assert A.closeness(acc["delta"] * 1000) == 1.0


def test_same_cross():
    p = np.zeros((C.N_BINS, C.N_BINS), np.int64)
    p[30, 31] = p[31, 30] = 3000   # both two-digit
    p[30, 50] = p[50, 30] = 1000   # two vs three digits
    assert abs(A.same_cross(p) - 3.0) < 1e-12


def _planted(dist, scale=1e9):
    v = np.arange(1, 10001)
    mass = np.bincount(C.fine_bin(v), weights=1.0 / v, minlength=C.N_FINE)
    cen = 10 ** ((np.arange(C.N_FINE) + 0.5) / C.FINE_PER_DECADE)
    P = np.outer(mass, mass) * np.exp(-dist(cen[:, None], cen[None, :]))
    out = np.zeros((C.N_BINS, C.N_BINS))
    out[:C.N_FINE, :C.N_FINE] = P / P.sum() * scale
    return out


def test_pmi_planted_lines():
    lg = lambda a, b: (np.log10(a) - np.log10(b)) ** 2 / 2.0  # noqa: E731  Gaussian in log
    lin = lambda a, b: np.abs(a - b) / 500.0  # noqa: E731
    assert abs(A.pmi_beta(_planted(lg)) - 1.0) < 0.05
    assert A.pmi_beta(_planted(lin)) > 3.0
    vec = A.pmi_line(_planted(lg))
    assert np.all(np.diff(vec) > 0)


def test_robust_beta(tmp_path):
    rng = np.random.default_rng(0)
    data = {}
    for s in A.SEEDS:
        groups = np.repeat(np.arange(10), 20)
        targets = np.round(10 ** (1 + groups / 3) * rng.uniform(0.9, 1.1, len(groups)))
        sc = np.zeros((17, len(groups), 5), np.float16)
        sc[:, :, 0] = (2.0 ** (np.log10(targets) - 1))[None, :]  # B = 2 at every layer
        data[f"seed{s}_targets"], data[f"seed{s}_groups"], data[f"seed{s}_pc_scores"] = targets, groups, sc
    np.savez(tmp_path / "x.npz", **data)
    assert abs(A.robust_beta(tmp_path / "x.npz")["beta"] - 2.0) < 0.02


def test_battery_finds_planted_effect():
    rng = np.random.default_rng(1)
    fams = ["a"] * 6 + ["b"] * 7 + ["c"] * 6 + ["d"] * 6
    code = np.r_[rng.uniform(0.02, 0.15, 7), np.zeros(18)]
    beta = rng.normal(1.0, 0.1, 25)
    table = {}
    for i in range(25):
        row = {"beta": beta[i], "family": fams[i], "code_share": code[i]}
        for s in ("all", "text", "code"):
            for m in A.METRICS:
                row[f"{s}:{m}"] = rng.normal() if (s != "code" or code[i] > 0) else float("nan")
        row["all:pmi_beta"] = row["text:pmi_beta"] = beta[i] + rng.normal(0, 0.02)
        table[f"r{i:02d}"] = row
    res = A.run_tests(table)
    assert res["primary"]["all:pmi_beta"]["r"] > 0.9 and res["primary"]["all:pmi_beta"]["passes_0.025"]
    assert res["familywise"]["r_zero_code"]["p_familywise"] < 0.01
    assert res["observed"]["all:pmi_beta"]["lofo_ratio"] < 0.5
    assert np.isnan(res["observed"]["code:pmi_beta"]["r_all"])


if __name__ == "__main__":
    import tempfile

    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames:
                with tempfile.TemporaryDirectory() as d:
                    fn(Path(d))
            else:
                fn()
            print("ok", name)
