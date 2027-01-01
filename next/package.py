"""Create a standalone, content-addressed worker without private research files."""

import hashlib
import sys
import tarfile
import tempfile
from pathlib import Path
from shutil import copyfile


def main(out):
    root = Path(__file__).resolve().parents[1]
    members = [
        "src/__init__.py",
        "src/acl_validation/geometry.py",
        "src/beta_fine.py",
        "src/spacing_fit.py",
    ]
    members += [
        "next/" + s
        for s in (
            "__init__.py worker.py ordering.py mechanism.py warp.py check_output.py "
            "test_warp.py test_mechanism.py test_ordering.py tokenizer.json.gz weights.json "
            "mechanism.md ordering.md warp.md RUNPOD.md start.sh requirements.txt"
        ).split()
    ]
    out.mkdir(exist_ok=True, parents=True)
    archive = out / "ACL-next.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "ACL-next"
        manifest = []
        for name in sorted(members):
            p = base / name
            p.parent.mkdir(exist_ok=True, parents=True)
            copyfile(root / name, p)
            manifest.append(
                hashlib.sha256(p.read_bytes()).hexdigest() + "  " + name + "\n"
            )
        (base / "SHA256SUMS").write_text("".join(manifest))
        with tarfile.open(archive, "w:gz") as f:
            f.add(base, arcname=base.name)
    Path(str(archive) + ".sha256").write_text(
        hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
