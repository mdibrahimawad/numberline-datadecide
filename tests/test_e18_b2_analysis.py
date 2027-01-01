"""E18 B2 analysis: the pre-registered verdict rule and a full re-run on the committed results."""

import json

import pytest

from src import e18_b2_analysis as b2


def test_verdict_rule_uses_both_seeds():
    e_code = 0.106
    assert b2.verdict([0.11, 0.10], e_code) == "reproduces"
    assert b2.verdict([0.06, 0.05], e_code) == "partial"      # one seed under half
    assert b2.verdict([0.001, 0.041], e_code) == "partial"    # text_eq: one seed above a quarter
    assert b2.verdict([0.001, 0.014], e_code) == "removes"
    assert b2.verdict([-0.056, -0.004], e_code) == "removes"


@pytest.mark.skipif(not (b2.RES / "b_report.json").exists(), reason="needs committed E18 results")
def test_analysis_reproduces_committed_verdicts():
    res = b2.analyse()
    want = {"code": "reproduces", "code_resample": "reproduces", "code_nospecial": "reproduces",
            "text_shuffle": "reproduces", "code_names": "partial", "text_eq": "partial", "synth_count": "partial",
            "math": "partial", "synth_ops": "removes", "text_codemix": "removes"}
    assert {a: r["verdict"] for a, r in res["arms"].items()} == want
    assert res["alpha_test"]["rho_ols"] == pytest.approx(0.236, abs=1e-3)
    assert res["alpha_test"]["alpha_explains"] is False
    assert res["e_code"] == pytest.approx(0.1055, abs=1e-3)
    json.dumps(res)  # the saved file must be plain JSON


def test_e18_archive_and_later_inputs_are_distinct():
    original = json.loads((b2.RES / "b2_final.json").read_text())
    replay = b2.analyse()
    later = b2.analyse(json.loads((b2.RES / "b_report.json").read_text()))
    for name, row in original["arms"].items():
        for key in ("e_eq", "d_alpha_ols", "d_alpha_mle"):
            assert replay["arms"][name][key] == pytest.approx(row[key], abs=1e-12, rel=0)
        assert replay["arms"][name]["verdict"] == later["arms"][name]["verdict"] == row["verdict"]
    assert later["alpha_test"]["rho_ols"] == pytest.approx(0.24848484848484845)
    assert later["e_code"] != pytest.approx(original["e_code"])
    for seed, value in enumerate(original["control_beta_eq"]):
        assert replay["control_trajectory"][f"s{seed}"][-1] == value
