from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from tools.codex_assets.pcr02_target_isolation import audit


class TestTargetIsolation(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def recording(self, name, samples, boundaries, source=None):
        raw = struct.pack(f"<{len(samples)}h", *samples)
        path = self.root / (name + ".pcm")
        path.write_bytes(raw)
        row = dict(external_pcm=path, samples=len(samples), pcm_sha256=sha256(raw).hexdigest(), targets=[boundaries])
        if source:
            row["source_pcm_sha256"] = source["pcm_sha256"]
        return row

    def test_same_target_in_different_streams_and_labels(self):
        fit = self.recording("fit", [0, 50, 51, 0], [1, 1, 3])
        trial = self.recording("trial", [0, 0, 50, 51, 0], [2, 2, 4])
        result = audit({"fit": fit}, {"trial": trial}, {})
        self.assertFalse(result["valid"])
        self.assertEqual(result["overlapping_source_streams"], 0)
        self.assertEqual(result["overlapping_target_identities"], 1)

    def test_noise_augmented_provenance_is_walked_to_original(self):
        parent = self.recording("parent", [0, 50, 51, 0], [1, 1, 3])
        child = self.recording("child", [1, 52, 49, 0], [1, 1, 3], parent)
        grandchild = self.recording("grandchild", [0, 49, 52, 1], [1, 1, 3], child)
        trial = self.recording("trial", [0, 0, 50, 51, 0], [1, 2, 4])
        result = audit({"grandchild": grandchild}, {"trial": trial}, {"parent": parent, "child": child})
        self.assertFalse(result["valid"])
        self.assertEqual(result["overlapping_targets"], {"train": 1, "evaluation": 1})
        with self.assertRaisesRegex(ValueError, "missing original PCM"):
            audit({"grandchild": grandchild}, {"trial": trial}, {"child": child})

    def test_clean_targets_and_tampered_audio(self):
        fit = self.recording("fit", [0, 50, 51, 0], [1, 1, 3])
        trial = self.recording("trial", [0, 0, 52, 51, 0], [1, 2, 4])
        self.assertTrue(audit({"fit": fit}, {"trial": trial}, {})["valid"])
        trial["external_pcm"].write_bytes(bytes(10))
        with self.assertRaisesRegex(ValueError, "PCM content"):
            audit({"fit": fit}, {"trial": trial}, {})
