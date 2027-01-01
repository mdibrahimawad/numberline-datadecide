"""Report provenance differences and fit instability from a full historical checkout."""

import csv
import json
import statistics
from pathlib import Path

from src import e18_b2_analysis as b


def audit():
    later = json.loads((b.RES / "b_report.json").read_text())
    archival = json.loads(
        (b.ROOT / "archive/branch-variants/E18/results/e18/b_report.json").read_text()
    )
    changed = {}
    for arm in ["control"] + b.ARMS:
        for seed in b.SEEDS:
            key = f"{arm}_s{seed}"
            values = [r["runs"][key]["evals"]["t100"]["eq"] for r in [archival, later]]
            if values[0] != values[1]:
                changed[key] = values
    reports = [b.analyse(), b.analyse(later)]
    summary = [{k: r[k] for k in ["e_code", "alpha_test"]} for r in reports]
    for arm in b.ARMS:
        assert reports[0]["arms"][arm]["verdict"] == reports[1]["arms"][arm]["verdict"]
    with Path("results/acl_validation/geometry/layers.csv").open() as f:
        rows = list(csv.DictReader(f))
    mismatches = [r for r in rows if float(r["log_error"]) > 0.001]
    sensitivity = []
    for r in mismatches:
        result = {
            k: r[k] for k in ["path", "seed", "layer", "beta", "original_beta", "r2"]
        }
        for field in ["beta", "original_beta"]:
            means = [
                statistics.mean(
                    float(a[field])
                    for a in rows
                    if a["seed"] == seed and a["path"] == r["path"]
                )
                for seed in ("45", "46", "47")
            ]
            result[field + "_means"] = means
            result[field + "_median"] = statistics.median(means)
        sensitivity.append(result)
    return dict(
        b2_changed=changed,
        historical_then_later=summary,
        layer_count=len(rows),
        fit_differences=sensitivity,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
