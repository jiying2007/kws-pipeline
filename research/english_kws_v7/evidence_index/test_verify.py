from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import verify


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.obj = verify.read_json(Path(__file__).with_name("index.json"))

    def reject(self, mutate):
        obj = deepcopy(self.obj)
        mutate(obj)
        with self.assertRaises(ValueError):
            verify.validate_index(obj)

    def test_current_index(self):
        self.assertEqual(verify.validate_index(self.obj)["versions"],
                         self.obj["version_span"][1] - self.obj["version_span"][0] + 1)

    def test_gap(self):
        self.reject(lambda x: x["records"].pop(1))

    def test_duplicate_version(self):
        self.reject(lambda x: x["records"].insert(1, deepcopy(x["records"][0])))

    def test_wrong_range(self):
        self.reject(lambda x: x["records"][0]["versions"].append(999))

    def test_extra_row_payload(self):
        self.reject(lambda x: x["records"][0].update({"raw_transcript": "anything"}))

    def test_private_locator(self):
        self.reject(lambda x: x["records"][0]["observations"].append("libfile_example"))

    def test_private_path(self):
        self.reject(lambda x: x["records"][0]["observations"].append("/workspace/a"))

    def test_private_wav(self):
        self.reject(lambda x: x["records"][0]["observations"].append("example.wav"))

    def test_nonpublic_link(self):
        self.reject(lambda x: x["historical_links"].append("https://example.com/private"))

    def test_metadata_promotion(self):
        self.reject(lambda x: x["records"][0].update(decision="RESEARCH_BASELINE"))

    def test_changed_gate(self):
        self.reject(lambda x: x["policy"].update(product_acceptance="PASS"))

    def test_duplicate_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.json"; p.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                verify.read_json(p)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture.zip"
        with zipfile.ZipFile(self.path, "w") as z:
            z.writestr("fixture.txt", "fixture")
        self.m = {"schema": verify.PRIVATE_SCHEMA, "archives": [self.record()]}

    def record(self):
        raw = self.path.read_bytes()
        return {"key": "local-test", "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    def test_byte_crc(self):
        self.assertEqual(verify.verify_archive(self.m, "local-test", self.path, crc=True)["crc_members"], 1)

    def test_same_size_tamper(self):
        data = bytearray(self.path.read_bytes()); data[10] ^= 1; self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "hash"):
            verify.verify_archive(self.m, "local-test", self.path)

    def test_missing_digest(self):
        self.m["archives"][0]["sha256"] = None
        with self.assertRaisesRegex(ValueError, "digest"):
            verify.verify_archive(self.m, "local-test", self.path)

    def test_ambiguous_key(self):
        self.m["archives"].append(self.record())
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            verify.verify_archive(self.m, "local-test", self.path)

    def test_traversal(self):
        with zipfile.ZipFile(self.path, "w") as z:
            z.writestr("../unsafe.txt", "fixture")
        self.m["archives"] = [self.record()]
        with self.assertRaisesRegex(ValueError, "unsafe"):
            verify.verify_archive(self.m, "local-test", self.path, crc=True)

    def test_missing_file(self):
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "local file"):
            verify.verify_archive(self.m, "local-test", self.path)


if __name__ == "__main__":
    unittest.main()
