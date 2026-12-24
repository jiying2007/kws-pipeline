from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import qbye


class QbyeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        q = np.array([[1., 0.], [0., 1.], [1., 0.]])
        assets = {"query": q, "own": q * 2., "alt": -q}
        entries = []
        for name, x in assets.items():
            file = self.root / (name + ".npy"); np.save(file, x)
            entries.append({"id": name, "path": file.name,
                            "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
        self.m = {"schema": qbye.SCHEMA, "features": entries,
                  "comparisons": [{"id": "1", "query": "query", "own": ["own"],
                                   "alternate": ["alt"], "region": "full"}]}

    def test_relative(self):
        r = qbye.run(self.m, self.root)
        self.assertTrue(r["rows"][0]["intended_closer"]); self.assertEqual(r["unique_comparisons"], 2)

    def test_all_regions(self):
        for region in qbye.REGIONS - {"duration"}:
            x = deepcopy(self.m); x["comparisons"][0]["region"] = region
            self.assertTrue(qbye.run(x, self.root)["rows"][0]["intended_closer"])

    def test_duration(self):
        x = deepcopy(self.m); x["comparisons"][0]["region"] = "duration"
        self.assertFalse(qbye.run(x, self.root)["rows"][0]["intended_closer"])

    def test_self(self):
        self.m["comparisons"][0]["own"] = ["query"]
        with self.assertRaisesRegex(ValueError, "self-reference"):
            qbye.run(self.m, self.root)

    def test_collision(self):
        self.m["features"][1]["path"] = self.m["features"][0]["path"]
        self.m["features"][1]["sha256"] = self.m["features"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "collision"):
            qbye.run(self.m, self.root)

    def test_hash(self):
        self.m["features"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            qbye.run(self.m, self.root)

    def test_traversal(self):
        self.m["features"][0]["path"] = "../query.npy"
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            qbye.run(self.m, self.root)

    def test_nonfinite(self):
        p = self.root / "query.npy"; np.save(p, np.full((3, 2), np.nan))
        self.m["features"][0]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "invalid feature array"):
            qbye.run(self.m, self.root)


if __name__ == "__main__":
    unittest.main()
