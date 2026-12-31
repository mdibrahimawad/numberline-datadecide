"""Verify all six original trees and archived variants in a full Git checkout."""

import csv
import subprocess
from pathlib import Path


def tree(ref):
    raw = subprocess.check_output(["git", "ls-tree", "-rz", ref])
    return {
        path: meta.split()[2]
        for row in raw.split(b"\0")
        if row
        for meta, path in [row.split(b"\t", 1)]
    }


def main():
    current = tree("HEAD")
    blobs = set(current.values())
    for ref in ("048e4c9", "3863aba", "a34f8a6", "42b69ee", "e42cf95", "ff18a90"):
        subprocess.run(["git", "merge-base", "--is-ancestor", ref, "HEAD"], check=True)
        old = tree(ref)
        missing = old.keys() - current.keys()
        lost = set(old.values()) - blobs
        if missing or lost:
            raise ValueError((ref, missing, lost))
        print(ref, len(old), "original paths and file contents accounted for")
    with Path("archive/branch-variants/inventory.csv").open() as f:
        for row in csv.DictReader(f):
            if current[row["preserved_path"].encode()] != row["git_blob"].encode():
                raise ValueError(row)


if __name__ == "__main__":
    main()
