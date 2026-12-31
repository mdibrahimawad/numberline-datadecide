import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.acl_validation import source_data as d


class SourceDataTests(unittest.TestCase):
    def test_disjoint_ranges(self):
        for key, n in d.BLOCKS.items():
            sizes = {"a": 123456789, "b": 567890123}
            rows = list(d.draw(key, sizes))
            self.assertEqual(rows, list(d.draw(key, dict(reversed(list(sizes.items()))))))
            self.assertEqual(len(rows), len(d.SEEDS) * n)
            self.assertEqual(len(set((r["path"], r["start"]) for r in rows)), len(rows))
            for r in rows:
                self.assertEqual(r["start"] % r["length"], 0)
                self.assertLessEqual(r["start"] + r["length"], r["total"])
                self.assertEqual(r["length"] * n, 2 * np.prod(d.SHAPES[key]))

    def test_range_guards(self):
        with patch.object(d, "urlopen") as op, patch.object(d.time, "sleep"):
            r = op.return_value.__enter__.return_value
            r.status = 206
            r.headers = {"Content-Range": "bytes 2-5/10"}
            r.read.return_value = b"abcd"
            self.assertEqual(d.fetch("https://example.org", (2, 4, 10)), b"abcd")
            with self.assertRaises(RuntimeError):
                d.fetch("https://example.org", (4, 4, 10))
            r.status = 200
            with self.assertRaises(RuntimeError):
                d.fetch("https://example.org", (2, 4, 10))

    def test_roundtrip(self):
        shapes = {"base": (32, 8, 256), "sc": (32, 256), "se": (32, 256)}
        sizes = [(key, {key: 4096000}) for key in shapes]

        def fetch(url, span):
            start, size, _ = span
            value = start // size + 10000 * list(shapes).index(url.split("/")[-1])
            return np.full(size // 2, value, dtype="<u2").tobytes()

        with tempfile.TemporaryDirectory() as td, patch.object(d, "SHAPES", shapes), \
                patch.object(d, "catalog", return_value=sizes), patch.object(d, "fetch", fetch), \
                patch.object(d, "verify_manifest"), patch("builtins.print"):
            d.stage(td)
            base, sc, se = d.load_seed(td, d.SEEDS[0])
            self.assertEqual(base.shape, shapes["base"])
            self.assertTrue((base < 10000).all())
            self.assertTrue((sc >= 10000).all() and (sc < 20000).all())
            self.assertTrue((se >= 20000).all())
            self.assertEqual(len(set(sc[:, 0])), d.BLOCKS["sc"])
            (Path(td) / f"{d.SEEDS[0]}_base.npy").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum"):
                d.stage(td)
