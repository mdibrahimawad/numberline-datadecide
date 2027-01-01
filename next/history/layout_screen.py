"""Synthetic feasibility audit only. No corpus frequency or learned effects are measured."""

import gzip
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent


def main():
    raw = gzip.decompress((HERE.parent / "tokenizer.json.gz").read_bytes())
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6"
    tokenizer = Tokenizer.from_str(raw.decode())

    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    a, b = ids(","), ids(";")
    assert len(a) == len(b) == 1
    report = {"tokenizer": sha, "arms": ["unchanged", "numeric", "identifier", "both"]}
    for sign in ("", "-"):
        good = 0
        for i in range(1000):
            context = f"f({i},"
            number = f"{sign}{i + 13}"
            name = ("x", "y", "size", "offset")[i % 4]
            control = context + number + ")\n" + context + name + ")"
            original = ids(control)
            valid = True
            for j in (0, 1):
                lines = control.splitlines()
                lines[j] = lines[j].replace(",", ";")
                changed = ids("\n".join(lines))
                diffs = [(x, y) for x, y in zip(original, changed) if x != y]
                valid &= len(original) == len(changed) and diffs == [(a[0], b[0])]
            both = ids(control.replace(",", ";"))
            valid &= (
                len(original) == len(both)
                and [(x, y) for x, y in zip(original, both) if x != y]
                == [(a[0], b[0])] * 2
            )
            good += int(valid)
        report["negative" if sign else "positive"] = {"total": 1000, "aligned": good}
    for x in ("f(12,345)", "f(12;345)", "f(12,-345)", "f(12;-345)"):
        report[x] = tokenizer.encode(x, add_special_tokens=False).tokens
    (HERE / "layout_screen.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
