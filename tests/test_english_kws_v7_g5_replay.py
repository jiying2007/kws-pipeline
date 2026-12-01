"""Run one actual C11 forward with analytic test weights and compare multiple bounded decoder points."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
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
                            self.wav, self.dir / name, raw_request=data)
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

    def test_assembly_recomputes_actual_files_for_both_packs(self):
        # Restrict only the experimental factorial to three rows in this transport test.
        # The statistical contract tests separately exercise 192/1152 phrases plus 20/40 hours.
        doc = json.loads(self.manifest.read_bytes())
        models = {"VOSEN": (self.pack, self.manifest, doc)}
        for name in ["MERO"]:
            current = dict(doc, candidate=name, candidate_id="hey-mero-v7")
            pack = self.dir / "second.kwv7"
            pack.write_bytes(fixtures.analytic_pack(2.))
            current["pack_sha256"] = replay.file_sha(pack)
            mfile = self.dir / "second.json"
            mfile.write_text(json.dumps(current))
            models[name] = pack, mfile, current
        plan = dict(stage="calibration", grid=self.req["parameters"],
                    packs={k: m[2]["pack_sha256"] for k, m in models.items()})
        negative = bytes(1024 * 2)
        nfile = self.dir / "silence.pcm"
        nfile.write_bytes(negative)
        sessions = {"silence": dict(mother_sha256=sha(negative), samples=1024)}
        audio = {"tone": dict(generation="returned", pcm_sha256=sha(self.raw), samples=8192,
                             word_end_sample=2400, acoustic_id="VOSEN", phoneme_receipt_sha256=sha(b"fixture")),
                 "unavailable": dict(generation="failed")}
        rows = {k: {} for k in audio}
        index = dict(stage=plan["stage"], packs=plan["packs"], design_sha256=replay.metrics.digest(plan),
                     runner_sha256=replay.file_sha(self.runner), trials={})
        with patch.object(replay.metrics, "cells", return_value=(rows,sessions)):
            for name, (pack, manifest, model) in models.items():
                assignments = {"unavailable": None}
                for ident, data, file in [("tone", self.raw, self.wav), ("silence", negative, nfile)]:
                    request = dict(self.req, trial_id=ident, samples=len(data)//2, pcm_sha256=sha(data),
                                   format="wav" if ident=="tone" else "s16le-16k-mono",
                                   pack_sha256=model["pack_sha256"], model_manifest_sha256=replay.file_sha(manifest),
                                   design_sha256=index["design_sha256"])
                    pin = replay.metrics.digest(request)
                    folder = self.dir / (name + ident)
                    replay.run(request, pin, plan, name, pack, manifest, self.runner, file, folder)
                    assignments[ident] = dict(directory=folder.name, returned_sha256=replay.file_sha(folder/"returned.json"),
                                             request_sha256=pin)
                index["trials"][name] = assignments
            generated = replay.assemble(plan, audio, index, self.dir)
            for name in models:
                self.assertEqual(generated["replays"][name][0]["phrases"], {"tone":[2432,6432],"unavailable":None})
                self.assertEqual(generated["replays"][name][1]["sessions"], {"silence":0})
            bound = self.dir / "MEROtone/working-point.binding"
            original = bound.read_bytes()
            bound.write_bytes(original[::-1])
            with self.assertRaisesRegex(ValueError, "candidate binding"):
                replay.assemble(plan, audio, index, self.dir)
            bound.write_bytes(original)
            (self.dir / "MEROtone/native-events.tsv").write_text("")
            with self.assertRaisesRegex(ValueError, "artifact hash"):
                replay.assemble(plan, audio, index, self.dir)

    def test_nonfinite_and_truncated_logits(self):
        f = self.dir / "short.f32"
        f.write_bytes(struct.pack("<4f", 0., 0., float("nan"), 0.))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            replay.inspect_frames(f, self.req["parameters"], 512)
        with self.assertRaisesRegex(ValueError, "frame count"):
            replay.inspect_frames(f, self.req["parameters"], 672)


if __name__ == "__main__":
    unittest.main()
