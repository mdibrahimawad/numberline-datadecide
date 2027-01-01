"""Offline export integrity and coverage. Run after extracting a trusted worker export."""

import json
import sys
from hashlib import sha256
from pathlib import Path


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def main(root, phase):
    checkpoints = json.loads(Path("next/weights.json").read_text())
    n = 0
    for key, weights in checkpoints.items():
        for study, names in {
            "warp": ["warp"],
            "ordering": ["plain", "comparison"],
            "mechanism": ["mechanism"],
        }.items():
            d = root / phase / key / study
            if not (d / "done.json").is_file():
                print("INCOMPLETE", key, study)
                continue
            m = json.loads((d / "done.json").read_text())
            i = m["identity"]
            if (i["phase"], i["key"], i["study"], i["code"]) != (
                phase,
                key,
                study,
                digest(Path("SHA256SUMS")),
            ):
                raise ValueError(d)
            if sorted(
                v for k, v in m["model"]["files"].items() if k.endswith(".safetensors")
            ) != sorted(weights):
                raise ValueError(d)
            for name in names:
                p = d / (name + ".json")
                if digest(p) != m["files"][p.name]:
                    raise ValueError(p)
                obj = json.loads(p.read_text())
            print(
                key,
                study,
                round(m["seconds"], 2),
                "seconds",
                round(m["peak_bytes"] / 2**30, 2),
                "GiB",
            )
            if phase == "full":
                if study == "warp":
                    print(obj["status"], obj["gates"])
                if study == "mechanism":
                    print(
                        obj["gate"],
                        obj.get("stop"),
                        obj["routes"]
                        .get("residual", {})
                        .get("summary", {})
                        .get("passed"),
                    )
                if study == "ordering":
                    print(obj["summary"])
            n += 1
    if n != 12:
        raise SystemExit("partial export")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
