"""Verify trusted, archived ACL studies on CPU. No model download or training."""

import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/acl_validation"
BUNDLES = ROOT / "experiments/acl_validation/bundles"
DIGESTS = {
    "five": "779ad1f354971942ae660fe5464d5d5f8f1f2c23a61280543612e34648668355",
    "ten": "50ced2784e148b650c284cbcdfceb1cf8f359a238e7d4c9ea40b21a5b026be3e",
}


def check(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Changed fields")
        for k in a:
            check(a[k], b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            check(x, y)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
    elif a != b:
        raise ValueError("Decision changed")


def prepare(study, temp):
    src = DATA / study
    bundle = BUNDLES / f"ACL-{study}-runpod.tar.gz"
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != DIGESTS[study]:
        raise ValueError("Wrong analysis bundle")
    with tarfile.open(bundle) as archive:
        for m in archive:
            if (
                not m.isfile()
                or ".." in Path(m.name).parts
                or not m.name.startswith("acl-" + study + "/")
            ):
                raise ValueError(m.name)
            dest = temp / m.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("wb") as f:
                shutil.copyfileobj(archive.extractfile(m), f)
    folder = temp / ("acl-" + study)
    if (src / "package.sha256").read_bytes() != (folder / "SHA256SUMS").read_bytes():
        raise ValueError("Wrong package manifest")
    meta = json.loads((src / "provenance.json").read_text())
    target = temp / f"{study}.tar.gz"
    with tarfile.open(target, "w:gz", compresslevel=1) as out:
        for name, digest in meta["original_members"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(name)
            if study == "ten" and name.endswith(".npz"):
                parts = sorted((src / "parts").glob(name + ".*"))
                data = b"".join(p.read_bytes() for p in parts)
            else:
                data = (src / name).read_bytes()
            if (
                name not in meta["omitted_operational_fields"]
                and hashlib.sha256(data).hexdigest() != digest
            ):
                raise ValueError("Bad member " + name)
            m = tarfile.TarInfo(name)
            m.size = len(data)
            out.addfile(m, io.BytesIO(data))
    return folder, target


def main():
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", PYTHONNOUSERSITE="1"
    )
    env.pop("PYTHONPATH", None)
    for study in ("five", "ten", "prototype", "audits"):
        for line in (DATA / study / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if hashlib.sha256((DATA / study / name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)
    with tempfile.TemporaryDirectory() as d:
        five, first = prepare("five", Path(d))
        ten, last = prepare("ten", Path(d))
        for folder, cmd in [
            (five, ["verify.py", str(first)]),
            (ten, ["run.py", "verify", str(last)]),
        ]:
            result = subprocess.run(
                [sys.executable, *cmd],
                cwd=folder,
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            if (
                DATA / folder.name[4:] / "summary.txt"
            ).read_text().strip() not in result.stdout:
                raise ValueError("Summary mismatch")
            print(folder.name, "verified", flush=True)
        # Recompute the layer-specific correction directly from the original NPZ members.
        sys.path.insert(0, str(ten / "audit"))
        import audit_patch
        import review

        design = json.loads(
            gzip.decompress((DATA / "five/design.json.gz").read_bytes())
        )
        patch = {}
        for p in (DATA / "five").glob("*/scores.npz"):
            with np.load(p, allow_pickle=False) as z:
                patch[p.parent.name] = audit_patch.audit(z, design)
        check(patch, json.loads((ten / "audit/patch.json").read_text()))
        check(review.review(), json.loads((DATA / "audits/review.json").read_text()))
        print("A1–A6 verified. H1 remains separate.")


if __name__ == "__main__":
    main()
