"""Run one actual C11 forward with analytic test weights and compare multiple bounded decoder points."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_english_kws_v7_native_events as fixtures
from test_english_kws_v7_g5_metrics import fixture
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
import g5_native_replay as replay


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.NativeEvents.setUpClass()
        cls.addClassCleanup(fixtures.NativeEvents.doClassCleanups)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.runner = fixtures.NativeEvents.runner
        self.pack = self.dir / "tones.kwv7"
        self.pack.write_bytes(fixtures.analytic_pack())
        self.raw = struct.pack("<8192h", *fixtures.tone_pcm())
        self.wav = self.dir / "tones.wav"
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(self.raw)
        self.manifest = self.dir / "model.json"
        model = dict(schema="english-kws-dual-track-v7-model-manifest-v1", candidate="VOSEN",
                     candidate_id="hey-vosen-v7", pack_bytes=self.pack.stat().st_size,
                     pack_sha256=replay.file_sha(self.pack), candidate_manifest_sha256=sha(b"analytic test source"))
        self.manifest.write_text(json.dumps(model))
        self.req = dict(schema="english-kws-v7-native-g5-input-v1", stage="calibration", trial_id="synthetic-tones",
                        design_sha256=sha(b"fixture design"), runner_sha256=replay.file_sha(self.runner),
                        model_manifest_sha256=replay.file_sha(self.manifest), pack_sha256=model["pack_sha256"],
                        source_candidate_manifest_sha256=model["candidate_manifest_sha256"],
                        parameters=[dict(max_gap_samples=16000, cooldown_samples=c) for c in [0, 5000]],
                        frontend_sha256=sha(b"fixture frontend"), firmware_sha256=sha(b"fixture build"),
                        samples=8192, format="wav", pcm_sha256=sha(self.raw))

        self.plan, _ = fixture("calibration")
        self.plan["packs"]["VOSEN"] = model["pack_sha256"]
        self.plan["grid"] = list(self.req["parameters"])
        self.req.update(design_sha256=replay.metrics.digest(self.plan), trial_id=self.plan["phrases"][0]["id"])

    def invoke(self, name):
        data = json.dumps(self.req).encode()
        result = replay.run(self.req, sha(data), self.plan, "VOSEN", self.pack, self.manifest, self.runner,
                            self.wav, self.dir / name)
        self.assertEqual(result, json.loads((self.dir / name / "returned.json").read_bytes()))
        return result

    def test_one_forward_grid_and_locked_callback(self):
        result = self.invoke("cal")
        self.assertEqual(result["frames"], 49)
        self.assertEqual(result["native_forwards"], 1)
        self.assertEqual([p["event_samples"] for p in result["points"]], [[2432, 6432], [2432]])
        with self.assertRaises(FileExistsError):
            self.invoke("cal")
        point = self.req["parameters"][1]
        point_record = dict(**point, candidate_id="hey-vosen-v7", pack_sha256=self.req["pack_sha256"],
                            schema="english-kws-v7-frozen-working-point-v1")
        lock = dict(ready=True, working_points={"VOSEN": point_record})
        self.req.update(stage="locked", parameters=[point], calibration_lock=lock,
                        calibration_lock_sha256=replay.metrics.digest(lock))
        self.plan, _ = fixture("locked", lock)
        self.plan["packs"]["VOSEN"] = self.req["pack_sha256"]
        self.req.update(design_sha256=replay.metrics.digest(self.plan), trial_id=self.plan["phrases"][0]["id"])
        locked = self.invoke("locked")
        self.assertEqual(locked["points"][0]["event_samples"], [2432])
        self.assertEqual(locked["native_logits_sha256"], result["native_logits_sha256"])
        self.req["parameters"] = [dict(max_gap_samples=16000, cooldown_samples=0)]
        with self.assertRaisesRegex(ValueError, "changed after calibration"):
            self.invoke("changed")

    def test_source_payload_and_runner_identity(self):
        self.req["pcm_sha256"] = sha(b"wrong")
        with self.assertRaisesRegex(ValueError, "PCM differs"):
            self.invoke("bad-source")
        self.assertFalse((self.dir / "bad-source" / "started.json").exists())
        self.req["runner_sha256"] = sha(b"wrong")
        with self.assertRaisesRegex(ValueError, "executable identity"):
            self.invoke("bad-runner")

    def test_nonfinite_and_truncated_logits(self):
        f = self.dir / "short.f32"
        f.write_bytes(struct.pack("<4f", 0., 0., float("nan"), 0.))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            replay.inspect_frames(f, self.req["parameters"], 512)
        with self.assertRaisesRegex(ValueError, "frame count"):
            replay.inspect_frames(f, self.req["parameters"], 672)


if __name__ == "__main__":
    unittest.main()
