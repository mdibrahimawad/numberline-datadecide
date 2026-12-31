"""Consistency checks across the released CPU tables and the archived inputs."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path("results/acl_validation")


def read(name):
    with (ROOT/name).open() as stream:
        return list(csv.DictReader(stream))


class OutputTests(unittest.TestCase):
    def test_recipe_join(self):
        metadata = {r["recipe"]: r for r in read("evidence/recipes.csv")}
        formats = {"eq": "joined", "eqcsp": "spaced", "prose": "prose"}
        rows = read("geometry/recipes.csv")
        self.assertEqual(len(metadata), 25)
        self.assertEqual(len(rows), 75)
        self.assertEqual({(r["recipe"], r["format"]) for r in rows},
                         {(name, fmt) for name in metadata for fmt in formats})
        for r in rows:
            source = metadata[r["recipe"]]
            self.assertAlmostEqual(float(r["beta"]), float(source[formats[r["format"]]]), delta=1e-7)
            self.assertEqual(int(source["stackexchange_paths"]) > 0, int(source["starcoder_paths"]) > 0)

    def test_sources(self):
        files = json.loads((ROOT/"evidence/provenance.json").read_text())["sha256"]
        for table in ("geometry/recipes", "geometry/cross_family", "geometry/matched_models", "training/inputs"):
            for r in read(table+".csv"):
                self.assertEqual(files.setdefault(r["path"],r["sha256"]), r["sha256"])
        for name, expected in files.items():
            self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), expected, name)

    def test_refits(self):
        for table, n in (("geometry",3723),("training",1722)):
            rows = read(table+"/layers.csv")
            self.assertEqual(len(rows), n)
            for r in rows:
                self.assertLess(float(r["log_error"]), 1e-6)
