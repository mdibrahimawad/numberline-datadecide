"""Generate paper rows and a complete control ledger from the final score report."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/acl_validation/ten"
OUT = ROOT / "paper/acl/validated"


def main():
    models = json.loads((DATA / "report.json").read_text())["models"]
    with (
        (OUT / "counting_rows.tex").open("w") as count,
        (OUT / "copying_rows.tex").open("w") as copy,
        (DATA / "controls.csv").open("w", newline="") as fp,
    ):
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "checkpoint",
                "task",
                "whole_wins",
                "suffix_wins",
                "trials_per_control",
                "eligible",
            ]
        )
        for size in ("300M", "1B"):
            for recipe, label in [("no_code", "reduced"), ("code", "full")]:
                key = size + "_" + recipe
                record = models[key]
                for name, row in record["tasks"].items():
                    wins = row["control_wins"]
                    if row["eligible"] != (min(wins) >= 168):
                        raise ValueError(key)
                    writer.writerow([key, name, *wins, 240, row["eligible"]])
                a = record["tasks"]["count"]["total"]["rates"]
                values = [
                    round(a[f][0] * 240) for f in ("spaced", "semicolon", "comma")
                ]
                values.extend(
                    [round(a["comma"][1] * 240), round(sum(a["comma"][2:]) * 240)]
                )
                b = record["copy"]
                counts = [round(800 * b["block"]["comma_" + k][0]) for k in b["labels"]]
                if sum(values[2:]) != 240 or sum(counts) != 800 or counts[-1]:
                    raise ValueError("Review denominators and unresolved labels")
                for file, cells in [
                    (count, values),
                    (copy, ["Passed" if b["competent"] else "Failed", *counts[:-1]]),
                ]:
                    print(
                        " & ".join([size + " " + label, *map(str, cells)]) + r" \\",
                        file=file,
                    )


if __name__ == "__main__":
    main()
