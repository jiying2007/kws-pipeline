"""Score/stream risks with analytic fixtures, not trained-model performance claims."""
from array import array
import copy
import ctypes as ct
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/english_kws_v7"
sys.path[:0] = [str(SOURCE), str(ROOT / "tests")]
import v7_ctc_scored as reference
import v7_device_binding_scored as binding
import g5_scored_native_replay as replay
import g5_metrics as metrics
import test_english_kws_v7_native_events as fixtures
from test_english_kws_v7_g5_metrics import fixture


def point(threshold=1.0, maximum=32, cooldown=0, minimum=3):
    return dict(decoder=reference.DECODER, min_window_frames=minimum, max_window_frames=maximum,
                cooldown_samples=cooldown, score_threshold=threshold, min_complete_margin=0.0)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class Parameters(ct.Structure):
    _fields_ = [("min_window_frames", ct.c_uint32), ("max_window_frames", ct.c_uint32),
                ("cooldown_samples", ct.c_uint64), ("score_threshold", ct.c_double),
                ("min_complete_margin", ct.c_double)]

    @classmethod
    def from_point(cls, p):
        return cls(*(p[name] for name, _ in cls._fields_))


class Event(ct.Structure):
    _fields_ = [("detected", ct.c_uint32), ("keyword_id", ct.c_uint32),
                ("available_after_sample", ct.c_uint64), ("score_available", ct.c_uint32),
                ("window_frames", ct.c_uint32), ("window_first_frame_sample", ct.c_uint64),
                ("score", ct.c_double), ("complete_margin", ct.c_double)]


Callback = ct.CFUNCTYPE(None, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_uint64, ct.c_uint64, ct.POINTER(Event))


def exhaustive_scores(logits):
    """Enumerate 4**T paths instead of reproducing the forward recurrence."""
    total, partial = [], []
    for path in itertools.product(range(4), repeat=len(logits)):
        collapsed = [x for i, x in enumerate(path) if x and (i == 0 or x != path[i - 1])]
        score = sum(row[x] - row[0] for row, x in zip(logits, path))
        if collapsed == [1, 2, 3]:
            total.append(score)
        elif collapsed in ([], [1], [1, 2]):
            partial.append(score)
    def summed(values):
        highest = max(values)
        return highest + math.log(sum(math.exp(x - highest) for x in values))
    full = summed(total)
    return full / len(logits), full - summed(partial)


class NativeScored(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.build = Path(cls.tmp.name)
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if not compiler:
            raise unittest.SkipTest("C compiler unavailable")
        args = [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-fno-fast-math",
                *[SOURCE / name for name in ("v7_ctc.c", "v7_kws_stream.c", "v7_ctc_scored.c", "v7_kws_scored.c",
                                             "v7_device_binding_scored.c", "v7_capture_epoch.c",
                                             "v7_capture_binding.c")], ROOT / "tools/sha256.c"]
        cls.runner = cls.build / "scored-dump"
        subprocess.run([*args, SOURCE / "v7_c11_dump_scored_logits.c", "-lm", "-o", cls.runner], check=True)
        library = cls.build / "scored.so"
        subprocess.run([*args, "-shared", "-fPIC", "-lm", "-o", library], check=True)
        cls.native = ct.CDLL(str(library))
        n = cls.native
        for name in ("en_v7_ctc_scored_state_bytes", "en_v7_kws_model_bytes", "en_v7_kws_scored_stream_bytes"):
            getattr(n, name).restype = ct.c_size_t
        n.en_v7_ctc_scored_init.argtypes = [ct.c_void_p, ct.c_uint32, ct.POINTER(Parameters)]
        n.en_v7_ctc_scored_accept.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float), ct.c_uint64, ct.POINTER(Event)]
        n.en_v7_ctc_scored_reset.argtypes = [ct.c_void_p]
        n.en_v7_ctc_scored_discontinuity.argtypes = [ct.c_void_p, ct.c_uint64]
        n.en_v7_kws_model_load.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_uint32]
        n.en_v7_kws_scored_init.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(Parameters)]
        n.en_v7_kws_scored_reset.argtypes = [ct.c_void_p]
        n.en_v7_kws_scored_discontinuity.argtypes = [ct.c_void_p, ct.c_uint64]
        n.en_v7_kws_scored_feed.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_uint64, Callback, ct.c_void_p]

    def native_decoder(self, p, keyword=1):
        state = ct.create_string_buffer(self.native.en_v7_ctc_scored_state_bytes())
        self.assertEqual(self.native.en_v7_ctc_scored_init(state, keyword, ct.byref(Parameters.from_point(p))), 0)
        return state

    def accept(self, state, row, clock):
        event = Event()
        status = self.native.en_v7_ctc_scored_accept(state, (ct.c_float * 4)(*row), clock, ct.byref(event))
        self.assertEqual(status, 0)
        return {name: getattr(event, name) for name, _ in Event._fields_}

    def test_full_ctc_sum_matches_independent_exhaustive_paths(self):
        base = [(0., 4., -3., -3.), (0., -3., 4., -3.), (0., -3., -3., 4.)]
        for length in (3, 4, 5, 6):
            rows = base[:1] + [(0., 2., -2., -2.)] * (length - 3) + base[1:]
            p = point(1e6, length, minimum=length)
            c, py = self.native_decoder(p), reference.Decoder(p)
            for i, row in enumerate(rows):
                actual = self.accept(c, row, 512 + 160 * i)
                expected = py.push(row, 512 + 160 * i)
            score, margin = exhaustive_scores(rows)
            self.assertEqual(actual["score_available"], 1)
            self.assertEqual(actual["detected"], 0)
            self.assertAlmostEqual(actual["score"], score, places=12)
            self.assertAlmostEqual(actual["complete_margin"], margin, places=12)
            self.assertEqual(actual, expected)

    def test_weak_argmax_and_strong_incomplete_prefix_do_not_fire(self):
        p = point(1.0, 64)
        for rows in ([(0., .01, 0., 0.), (0., 0., .01, 0.), (0., 0., 0., .01)],
                     [(0., 12., -12., -12.)] * 20 + [(0., -12., 12., -12.)] * 20):
            state = self.native_decoder(p)
            self.assertFalse(any(self.accept(state, row, 512 + 160 * i)["detected"] for i, row in enumerate(rows)))

    def test_each_threshold_replays_state_instead_of_filtering_events(self):
        rows = [(0., 3., -6., -6.), (0., -6., 3., -6.), (0., -6., -6., 3.)]
        rows += [(6., 0., 0., 0.)] * 3
        rows += [(0., 8., -6., -6.), (0., -6., 8., -6.), (0., -6., -6., 8.)]
        results = []
        for threshold in (2., 5.):
            p = point(threshold, maximum=3, cooldown=1600)
            state, py = self.native_decoder(p), reference.Decoder(p)
            events = []
            for i, row in enumerate(rows):
                actual = self.accept(state, row, 512 + 160 * i)
                self.assertEqual(actual, py.push(row, 512 + 160 * i))
                if actual["detected"]:
                    events.append(actual["available_after_sample"])
            results.append(events)
        self.assertEqual(results, [[832], [1792]])

    def test_c_python_random_stream_reset_discontinuity_and_clock_rejection(self):
        rng = random.Random(12209)
        p = point(1.0, maximum=24, cooldown=320)
        state, py = self.native_decoder(p, 2), reference.Decoder(p, 2)
        rows = [[float(rng.randrange(-8, 9)) for _ in range(4)] for _ in range(160)]
        for i, row in enumerate(rows):
            actual, expected = self.accept(state, row, 512 + i * 160), py.push(row, 512 + i * 160)
            for key in actual:
                if isinstance(actual[key], float):
                    self.assertAlmostEqual(actual[key], expected[key], places=11)
                else:
                    self.assertEqual(actual[key], expected[key])
        before = state.raw
        output = Event(9, 9, 9, 9, 9, 9, 9, 9)
        original = bytes(output)
        self.assertEqual(self.native.en_v7_ctc_scored_accept(state, (ct.c_float * 4)(0, 1, 2, 3),
                         26000, ct.byref(output)), -2)
        self.assertEqual(state.raw, before)
        self.assertEqual(bytes(output), original)
        clock = 512 + 160 * len(rows)
        self.assertEqual(self.native.en_v7_ctc_scored_accept(state, (ct.c_float * 4)(0, math.nan, 2, 3),
                         clock, ct.byref(output)), -3)
        self.assertEqual(state.raw, before)
        self.assertEqual(bytes(output), original)
        for reset in (True, False):
            if reset:
                self.assertEqual(self.native.en_v7_ctc_scored_reset(state), 0)
                py.reset(); start = 512
            else:
                self.assertEqual(self.native.en_v7_ctc_scored_discontinuity(state, 10000), 0)
                py.discontinuity(10000); start = 10512
            for i, row in enumerate(rows[:8]):
                self.assertEqual(self.accept(state, row, start + i * 160), py.push(row, start + i * 160))

    def test_gap_clears_partial_target_and_uint64_cooldown_saturates(self):
        p = point(1, maximum=3, cooldown=5000)
        s = self.native_decoder(p)
        self.accept(s, (0, 8, -8, -8), 512)
        self.accept(s, (0, -8, 8, -8), 672)
        self.assertEqual(self.native.en_v7_ctc_scored_discontinuity(s, 1000), 0)
        self.assertEqual(self.accept(s, (0, -8, -8, 8), 1512)["detected"], 0)
        self.assertEqual(self.native.en_v7_ctc_scored_reset(s), 0)
        start = reference.UINT64_MAX - 321
        for i, row in enumerate([(0, 8, -8, -8), (0, -8, 8, -8), (0, -8, -8, 8)]):
            event = self.accept(s, row, start + 160 * i)
        self.assertEqual(event["detected"], 1)
        self.assertEqual(event["available_after_sample"], reference.UINT64_MAX - 1)

    def test_pcm_chunks_reset_and_gap_keep_native_scores_identical(self):
        n = self.native
        model = ct.create_string_buffer(n.en_v7_kws_model_bytes())
        stream = ct.create_string_buffer(n.en_v7_kws_scored_stream_bytes())
        pack = fixtures.analytic_pack()
        self.assertEqual(n.en_v7_kws_model_load(model, pack, len(pack), 2), 0)
        p = point(.5, maximum=32, cooldown=500)
        pcm = fixtures.tone_pcm()
        seen = []
        @Callback
        def record(_user, logits, frame, clock, event):
            seen.append((frame, clock, tuple(logits[:4]),
                         {name: getattr(event.contents, name) for name, _ in Event._fields_}))
        whole = None
        for sizes in [(len(pcm),), (1, 511, 17, 160, 1023)]:
            self.assertEqual(n.en_v7_kws_scored_init(stream, model, ct.byref(Parameters.from_point(p))), 0)
            seen.clear(); offset = turn = 0
            while offset < len(pcm):
                count = min(sizes[turn % len(sizes)], len(pcm) - offset)
                self.assertEqual(n.en_v7_kws_scored_feed(stream, pcm.buffer_info()[0] + 2 * offset,
                                 count, offset, record, None), 0)
                offset += count; turn += 1
            py = reference.Decoder(p, 2)
            for frame, clock, logits, event in seen:
                expected = py.push(logits, clock)
                self.assertEqual(event, expected)
            self.assertEqual(len(seen), 49)
            if whole is None:
                whole = list(seen)
            else:
                self.assertEqual(whole, seen)
        self.assertTrue(any(row[3]["detected"] for row in seen))
        self.assertEqual(n.en_v7_kws_scored_reset(stream), 0)
        seen.clear()
        self.assertEqual(n.en_v7_kws_scored_feed(stream, pcm.buffer_info()[0], len(pcm), 0, record, None), 0)
        self.assertEqual(seen, whole)
        self.assertEqual(n.en_v7_kws_scored_discontinuity(stream, 20000), 0)
        seen.clear()
        self.assertEqual(n.en_v7_kws_scored_feed(stream, pcm.buffer_info()[0], len(pcm), 20000, record, None), 0)
        self.assertEqual([r[1] - 20000 for r in seen], [r[1] for r in whole])
        self.assertEqual([r[3]["detected"] for r in seen], [r[3]["detected"] for r in whole])

    def replay_fixture(self, directory):
        pack = directory / "analytic.kwv7"
        pack.write_bytes(fixtures.analytic_pack())
        audio = directory / "tones.pcm"
        audio.write_bytes(struct.pack("<8192h", *fixtures.tone_pcm()))
        manifest = directory / "model.json"
        model = dict(schema=binding.MODEL_SCHEMA, candidate="VOSEN", keyword_id=1,
                     candidate_id="hey-vosen-v7", pack_bytes=pack.stat().st_size, pack_sha256=sha(pack.read_bytes()),
                     candidate_manifest_sha256=sha(b"analytic fixture, no trained model"),
                     training_protocol_sha256=sha(b"fixture training protocol"), source_qualification_id=sha(b"fixture admission"),
                     training_release_sha256=sha(b"fixture external admission release"),
                     snapshot_sha256=sha(b"fixture snapshot"), checkpoint_sha256=sha(b"fixture weights"),
                     export_parity_passed=True, promotion_allowed=False, synthetic_research_only=True,
                     export_parity=dict(passed=True, allclose=True, max_abs=0., atol=.002, rtol=.002, compared_frames=49,
                                        native_forwards=1, runner_sha256=sha(b"fixture parity runner"),
                                        source_sha256={name: sha(("fixture source " + name).encode()) for name in
                                            ("v7_c11_dump_logits.c", "v7_ctc.c", "v7_kws_stream.c", "v7_device_binding.c", "sha256.c")}))
        model["export_parity_sha256"] = sha(json.dumps(model["export_parity"], sort_keys=True, ensure_ascii=False,
                                                       separators=(",", ":"), allow_nan=False).encode() + b"\n")
        manifest.write_text(json.dumps(model))
        plan, _ = fixture("calibration")
        plan["packs"]["VOSEN"] = model["pack_sha256"]
        plan["grid"] = [point(.5, 32, 0), point(100., 32, 0)]
        request = dict(schema=replay.SCHEMA, stage="calibration", trial_id=plan["phrases"][0]["id"],
                       design_sha256=metrics.digest(plan), runner_sha256=sha(self.runner.read_bytes()),
                       model_manifest_sha256=sha(manifest.read_bytes()), pack_sha256=model["pack_sha256"],
                       source_candidate_manifest_sha256=model["candidate_manifest_sha256"], parameters=plan["grid"],
                       frontend_sha256=sha(b"fixture frontend"), firmware_sha256=sha(b"fixture firmware"),
                       timeout_seconds=30, samples=8192, format="s16le-16k-mono", pcm_sha256=sha(audio.read_bytes()))
        return pack, audio, manifest, model, plan, request

    def test_real_pack_pcm_runner_grid_locked_pin_and_downgrade(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack, audio, manifest, model, plan, request = self.replay_fixture(root)
            def invoke(name):
                return replay.run(request, metrics.digest(request), plan, "VOSEN", pack, manifest,
                                  self.runner, audio, root / name)
            result = invoke("cal")
            self.assertEqual((result["native_forwards"], result["frames"]), (1, 49))
            self.assertTrue(result["points"][0]["event_samples"])
            self.assertFalse(result["points"][1]["event_samples"])
            with self.assertRaises(FileExistsError):
                invoke("cal")
            selected = plan["grid"][0]
            w = dict(**selected, schema=reference.POINT_SCHEMA, candidate_id="hey-vosen-v7", pack_sha256=model["pack_sha256"])
            lock = dict(ready=True, working_points={"VOSEN": w})
            plan, _ = fixture("locked", lock)
            plan["packs"]["VOSEN"] = model["pack_sha256"]
            request.update(stage="locked", trial_id=plan["phrases"][0]["id"], design_sha256=metrics.digest(plan),
                           parameters=[selected], calibration_lock=lock, calibration_lock_sha256=metrics.digest(lock))
            locked = invoke("locked")
            self.assertEqual(locked["points"][0], result["points"][0])
            request["parameters"] = [point(2., 32)]
            with self.assertRaisesRegex(ValueError, "changed after calibration"):
                invoke("changed")
            data = binding.encode(pack.read_bytes(), model, w, request["frontend_sha256"], request["firmware_sha256"])
            for candidate, record, frontend in [(2, data, request["frontend_sha256"]),
                    (1, data[:8] + bytes(4) + data[12:], request["frontend_sha256"]),
                    (1, data, sha(b"wrong frontend")), (1, b"KWV7BND1" + data[8:], request["frontend_sha256"])]:
                binding_file = root / "rejected.binding"
                binding_file.write_bytes(record)
                completed = subprocess.run([self.runner, binding_file, sha(record), frontend, request["firmware_sha256"],
                                            pack, audio, str(candidate), root / "bad.f32", root / "bad.tsv"], capture_output=True)
                self.assertNotEqual(completed.returncode, 0)
                self.assertFalse((root / "bad.f32").exists())

    def test_truncated_nonfinite_inputs_and_registered_parameters_fail(self):
        for p in [dict(point(), score_threshold=math.nan), dict(point(), min_complete_margin=-1),
                  dict(point(), min_window_frames=2), dict(point(), max_window_frames=257),
                  dict(point(), cooldown_samples=True), dict(point(), unexpected=1)]:
            with self.assertRaises(ValueError):
                reference.point_parameters(p)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "logits.f32"
            path.write_bytes(struct.pack("<4f", 0, math.nan, 0, 0))
            with self.assertRaises(ValueError):
                replay.inspect_frames(path, [point()], 512, 1)
            with self.assertRaisesRegex(ValueError, "frame count"):
                replay.inspect_frames(path, [point()], 672, 1)

    def test_new_assembly_recomputes_both_candidates_and_original_provenance(self):
        self.check_assembly(scoped=False)

    def test_scoped_native_replay_carries_runtime_identity_and_refuses_swap(self):
        self.check_assembly(scoped=True)

    def test_scoped_replay_executes_the_checked_snapshot_after_source_replacement(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack, audio, manifest, _, plan, request = self.replay_fixture(root)
            plan["runtime_scope"] = dict(schema=metrics.RUNTIME_SCOPE_SCHEMA,
                                         **{k: request[k] for k in metrics.RUNTIME_SCOPE_SHARED},
                                         model_manifest_sha256={"VOSEN": request["model_manifest_sha256"],
                                                                "MERO": sha(b"unused fixture manifest")})
            request.update(schema=replay.SCOPED_SCHEMA, design_sha256=metrics.digest(plan))
            runner = root / "runner"
            loaded = self.runner.read_bytes()
            substitute = b"#!/bin/sh\nexit 70\n"

            def install(contents):
                replacement = root / "incoming"
                replacement.write_bytes(contents)
                replacement.chmod(0o700)
                replacement.replace(runner)

            def invoke(name):
                return replay.run(request, metrics.digest(request), plan, "VOSEN", pack, manifest,
                                  runner, audio, root / name)

            install(substitute)
            with self.assertRaisesRegex(ValueError, "executable snapshot differs"):
                invoke("before")
            self.assertFalse((root / "before/started.json").exists())
            self.assertFalse((root / "before/native-logits.f32").exists())

            install(loaded)
            runner.chmod(0o600)
            with self.assertRaisesRegex(ValueError, "regular executable"):
                invoke("non-executable")
            self.assertFalse((root / "non-executable/started.json").exists())

            install(loaded)
            transfer = replay.legacy.transfer_pcm
            def change_source_after_snapshot(*args):
                install(substitute)
                return transfer(*args)

            with patch.object(replay.legacy, "transfer_pcm", side_effect=change_source_after_snapshot):
                result = invoke("after")
            self.assertEqual(runner.read_bytes(), substitute)
            self.assertNotEqual(sha(substitute), result["runner_sha256"])
            self.assertEqual(sha(loaded), result["runner_sha256"])
            self.assertEqual((result["native_forwards"], result["frames"]), (1, 49))
            self.assertEqual(result, json.loads((root / "after/returned.json").read_bytes()))

    def test_scoped_checkpoint_distinguishes_native_exit_from_final_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack, audio, manifest, _, plan, request = self.replay_fixture(root)
            plan["runtime_scope"] = dict(schema=metrics.RUNTIME_SCOPE_SCHEMA,
                                         **{k: request[k] for k in metrics.RUNTIME_SCOPE_SHARED},
                                         model_manifest_sha256={"VOSEN": request["model_manifest_sha256"],
                                                                "MERO": sha(b"unused fixture manifest")})
            request["schema"] = replay.SCOPED_SCHEMA

            def invoke(name, runner):
                request["runner_sha256"] = sha(runner.read_bytes())
                plan["runtime_scope"]["runner_sha256"] = request["runner_sha256"]
                request["design_sha256"] = metrics.digest(plan)
                return replay.run(request, metrics.digest(request), plan, "VOSEN", pack, manifest,
                                  runner, audio, root / name)

            invalid = root / "failing-executable"
            invalid.write_text('#!/bin/sh\nprintf x > "$8"\nexit 73\n')
            invalid.chmod(0o700)
            with self.assertRaises(subprocess.CalledProcessError) as cm:
                invoke("failed-native", invalid)
            self.assertEqual(cm.exception.returncode, 73)
            self.assertTrue((root / "failed-native/started.json").is_file())
            self.assertEqual((root / "failed-native/native-logits.f32").read_bytes(), b"x")
            self.assertFalse((root / "failed-native/native-completed.json").exists())
            self.assertFalse((root / "failed-native/returned.json").exists())

            with patch.object(replay, "inspect_frames", side_effect=ValueError("injected verification failure")):
                with self.assertRaisesRegex(ValueError, "injected verification failure"):
                    invoke("failed-verification", self.runner)
            run_dir = root / "failed-verification"
            receipt = json.loads((run_dir / "native-completed.json").read_bytes())
            self.assertEqual(receipt["schema"], replay.NATIVE_COMPLETED_SCHEMA)
            self.assertEqual((receipt["state"], receipt["native_exit_status"]), ("pending_validation", 0))
            self.assertEqual(receipt["original_start"], json.loads((run_dir / "started.json").read_bytes()))
            for name in ("native-logits.f32", "native-scored-events.tsv"):
                data = (run_dir / name).read_bytes()
                self.assertEqual(receipt["outputs"][name], dict(bytes=len(data), sha256=sha(data)))
            self.assertEqual(receipt["outputs"]["native-logits.f32"]["bytes"], 49 * 16)
            self.assertFalse((run_dir / "returned.json").exists())

            existing_callbacks_check = replay.check_callbacks
            def alter_callbacks_after_check(path, expected):
                existing_callbacks_check(path, expected)
                with path.open("ab") as data:
                    data.write(b"changed raw file")
            with patch.object(replay, "check_callbacks", side_effect=alter_callbacks_after_check):
                with self.assertRaisesRegex(ValueError, "native output changed after checkpoint"):
                    invoke("changed-output", self.runner)
            self.assertTrue((root / "changed-output/native-completed.json").is_file())
            self.assertFalse((root / "changed-output/returned.json").exists())

    def test_scoped_final_write_interruption_never_exposes_partial_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack, audio, manifest, _, plan, request = self.replay_fixture(root)
            plan["runtime_scope"] = dict(schema=metrics.RUNTIME_SCOPE_SCHEMA,
                                         **{k: request[k] for k in metrics.RUNTIME_SCOPE_SHARED},
                                         model_manifest_sha256={"VOSEN": request["model_manifest_sha256"],
                                                                "MERO": sha(b"unused fixture manifest")})
            request.update(schema=replay.SCOPED_SCHEMA, design_sha256=metrics.digest(plan))
            output = root / "interrupted-final"
            final = output / "returned.json"
            original_dump = replay.json.dump
            public_during_dump = []

            def interrupt(value, target, *args, **kwargs):
                if "native_logits_sha256" in value:
                    public_during_dump.append(final.exists())
                    target.write('{"interrupted":')
                    target.flush()
                    raise OSError("injected final receipt store failure")
                return original_dump(value, target, *args, **kwargs)

            with patch.object(replay.json, "dump", side_effect=interrupt):
                with self.assertRaisesRegex(OSError, "injected final receipt store failure"):
                    replay.run(request, metrics.digest(request), plan, "VOSEN", pack, manifest,
                               self.runner, audio, output)
            self.assertFalse(final.exists(), f"partial authoritative receipt published: {final.read_bytes()!r}"
                             if final.exists() else "")
            self.assertEqual(public_during_dump, [False])
            marker = json.loads((output / "native-completed.json").read_bytes())
            self.assertEqual(marker["state"], "pending_validation")
            self.assertEqual(marker["native_exit_status"], 0)
            for filename, identity in marker["outputs"].items():
                payload = (output / filename).read_bytes()
                self.assertEqual(identity, dict(bytes=len(payload), sha256=sha(payload)))
            # These diagnostic recomputations require no second C process and
            # do not issue the missing authoritative receipt.
            events = replay.inspect_frames(output / "native-logits.f32", request["parameters"],
                                           request["samples"], 1)
            replay.check_callbacks(output / "native-scored-events.tsv", events[0])
            self.assertEqual(marker["outputs"]["native-logits.f32"]["bytes"], 49 * 16)
            self.assertFalse(final.exists())

    def test_pending_cli_rebinds_original_artifacts_without_native_or_final_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack, audio, manifest, _, plan, request = self.replay_fixture(root)
            runner = root / "one-time-runner"
            runner.write_bytes(self.runner.read_bytes())
            runner.chmod(0o700)
            plan["runtime_scope"] = dict(schema=metrics.RUNTIME_SCOPE_SCHEMA,
                                         **{k: request[k] for k in metrics.RUNTIME_SCOPE_SHARED},
                                         model_manifest_sha256={"VOSEN": request["model_manifest_sha256"],
                                                                "MERO": sha(b"unused fixture manifest")})
            request.update(schema=replay.SCOPED_SCHEMA, design_sha256=metrics.digest(plan))
            output = root / "only-start-once"
            with patch.object(replay, "inspect_frames", side_effect=ValueError("pause after native")):
                with self.assertRaisesRegex(ValueError, "pause after native"):
                    replay.run(request, metrics.digest(request), plan, "VOSEN", pack, manifest,
                               runner, audio, output)
            # The offline verifier cannot use these: the original native
            # executable, pack, and PCM are no longer available.
            for transient in (runner, pack, audio):
                transient.unlink()
            preserved = {p.name: p.read_bytes() for p in output.iterdir()}
            design = root / "frozen-design.json"
            design.write_text(json.dumps(plan, indent=2) + "\n")
            design_bytes = design.read_bytes()
            command = [sys.executable, "-I", "-S", "-B", str(Path(replay.__file__)),
                       "verify-pending", "--bundle", str(output), "--design", str(design)]
            pins = [sha(design.read_bytes()), sha(preserved["request.json"]),
                    sha(preserved["native-completed.json"])]

            def verify(p=tuple(pins)):
                args = [a for label, digest in zip(("design", "request", "checkpoint"), p)
                        for a in ("--" + label + "-sha256", digest)]
                return subprocess.run(command + args, capture_output=True, text=True, timeout=30)

            success = verify()
            self.assertEqual(success.returncode, 0, success.stderr)
            doc = json.loads(success.stdout)
            self.assertEqual((doc["state"], doc["frames"], doc["new_native_forwards"]),
                             ("verified_pending_only", 49, 0))
            self.assertFalse(doc["authoritative_return_written"])
            self.assertFalse(doc["promotion_allowed"])
            self.assertEqual(len(doc["point_event_counts"]), len(request["parameters"]))
            self.assertEqual(doc["design_file_sha256"], pins[0])
            self.assertEqual(doc["design_sha256"], metrics.digest(plan))
            self.assertNotEqual(doc["design_file_sha256"], doc["design_sha256"])
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, preserved)

            def reject(p, message):
                result = verify(p)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn(message, result.stderr)
                self.assertNotIn("Traceback", result.stderr)

            request_path = output / "request.json"
            marker_path = output / "native-completed.json"
            manifest_path = output / "model-manifest.json"
            design.write_bytes(b"[]")
            reject([sha(b"[]"), *pins[1:]], "pending design must be a JSON object")
            design.write_bytes(design_bytes)
            request_path.write_bytes(b"[]")
            reject([pins[0], sha(b"[]"), pins[2]], "pending request must be a JSON object")
            request_path.write_bytes(preserved[request_path.name])
            wrong_start = json.loads(preserved[marker_path.name])
            wrong_start["original_start"] = []
            marker_path.write_text(json.dumps(wrong_start))
            reject(pins[:2] + [sha(marker_path.read_bytes())], "pending original start must be a JSON object")
            marker_path.write_bytes(preserved[marker_path.name])

            for field, values, message in (("timeout_seconds", (0, True, 86401, "15"), "bounded native replay timeout"),
                                           ("format", ("mp3", ["wav"]), "mono 16 kHz signed int16 PCM")):
                for value in values:
                    invalid = dict(request, **{field: value})
                    request_path.write_text(json.dumps(invalid))
                    reject([pins[0], sha(request_path.read_bytes()), pins[2]], message)
            request_path.write_bytes(preserved[request_path.name])

            bad_plan = copy.deepcopy(plan)
            bad_plan["runtime_scope"]["model_manifest_sha256"]["VOSEN"] = sha(b"[]")
            bad_request = dict(request, design_sha256=metrics.digest(bad_plan), model_manifest_sha256=sha(b"[]"))
            design.write_text(json.dumps(bad_plan))
            request_path.write_text(json.dumps(bad_request))
            manifest_path.write_bytes(b"[]")
            reject([sha(design.read_bytes()), sha(request_path.read_bytes()), pins[2]],
                   "pending model manifest must be a JSON object")
            design.write_bytes(design_bytes)
            request_path.write_bytes(preserved[request_path.name])
            manifest_path.write_bytes(preserved[manifest_path.name])

            for i in range(len(pins)):
                bad = list(pins)
                bad[i] = sha(b"wrong independent hash")
                failure = verify(bad)
                self.assertEqual(failure.returncode, 2)
                self.assertEqual(failure.stdout, "")

            for name in ("native-logits.f32", "started.json", "model-manifest.json",
                         "scored-working-point.binding"):
                path = output / name
                original = preserved[name]
                path.write_bytes(bytes((original[0] ^ 1,)) + original[1:])
                failure = verify()
                self.assertEqual(failure.returncode, 2, failure.stdout)
                self.assertIn(name, failure.stderr)
                path.write_bytes(original)

            event_name = "native-scored-events.tsv"
            events = output / event_name
            outside = root / "not-bundled.tsv"
            outside.write_bytes(preserved[event_name])
            events.unlink()
            events.symlink_to(outside)
            self.assertEqual(verify().returncode, 2)
            events.unlink()
            # Even when the modified callback bytes have a matching supplied
            # checkpoint hash, independent replay must reject their content.
            events.write_bytes(b"")
            marker_path = output / "native-completed.json"
            marker = json.loads(preserved[marker_path.name])
            marker["outputs"][event_name] = dict(bytes=0, sha256=sha(b""))
            marker_path.write_text(json.dumps(marker))
            mismatch = verify(pins[:2] + [sha(marker_path.read_bytes())])
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("callback count differs", mismatch.stderr)
            events.write_bytes(preserved[event_name])
            marker_path.write_bytes(preserved[marker_path.name])

            (output / "returned.json").write_text("already present")
            self.assertIn("not pending", verify().stderr)
            self.assertEqual((output / "returned.json").read_text(), "already present")
            (output / "returned.json").unlink()
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, preserved)

    def check_assembly(self, scoped):
        # Only the transport factorial is reduced. The unchanged G5 statistical
        # tests exercise its full registered 192/1152 and 20/40h shapes.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack, audio_file, manifest, model, _, request = self.replay_fixture(root)
            models = {"VOSEN": (pack, manifest, model)}
            second = root / "second.kwv7"
            second.write_bytes(fixtures.analytic_pack(2.))
            other = dict(model, candidate="MERO", candidate_id="hey-mero-v7", keyword_id=2,
                         pack_sha256=sha(second.read_bytes()))
            other_manifest = root / "second.json"
            other_manifest.write_text(json.dumps(other))
            models["MERO"] = second, other_manifest, other
            plan = dict(stage="calibration", grid=request["parameters"],
                        packs={key: value[2]["pack_sha256"] for key, value in models.items()})
            if scoped:
                plan["runtime_scope"] = dict(schema=metrics.RUNTIME_SCOPE_SCHEMA,
                                             **{k: request[k] for k in metrics.RUNTIME_SCOPE_SHARED},
                                             model_manifest_sha256={
                                                 k: sha(v[1].read_bytes()) for k, v in models.items()})
                request["schema"] = replay.SCOPED_SCHEMA
            negative = root / "silence.pcm"
            negative.write_bytes(bytes(2048))
            sessions = {"silence": dict(mother_sha256=sha(negative.read_bytes()), samples=1024)}
            audio = {"tone": dict(generation="returned", pcm_sha256=sha(audio_file.read_bytes()), samples=8192,
                                  word_end_sample=2400, acoustic_id="VOSEN", phoneme_receipt_sha256=sha(b"test evidence")),
                     "failed": dict(generation="failed")}
            rows = {key: {} for key in audio}
            index = dict(schema=request["schema"], stage="calibration", design_sha256=metrics.digest(plan),
                         packs=plan["packs"], runner_sha256=sha(self.runner.read_bytes()), trials={})
            with patch.object(metrics, "cells", return_value=(rows, sessions)):
                for candidate, (model_pack, model_file, model_doc) in models.items():
                    index["trials"][candidate] = {"failed": None}
                    for ident, source in [("tone", audio_file), ("silence", negative)]:
                        req = dict(request, trial_id=ident, samples=source.stat().st_size // 2,
                                   pcm_sha256=sha(source.read_bytes()), pack_sha256=model_doc["pack_sha256"],
                                   model_manifest_sha256=sha(model_file.read_bytes()), design_sha256=metrics.digest(plan))
                        folder = root / (candidate + ident)
                        replay.run(req, metrics.digest(req), plan, candidate, model_pack, model_file,
                                   self.runner, source, folder)
                        index["trials"][candidate][ident] = dict(directory=folder.name,
                            request_sha256=metrics.digest(req), returned_sha256=sha((folder / "returned.json").read_bytes()))
                result = replay.assemble(plan, audio, index, root)
                self.assertEqual(result.get("runtime_scope"), plan.get("runtime_scope"))
                if scoped:
                    ready = root / "MEROtone/returned.json"
                    pending = ready.with_suffix(".test-hidden")
                    ready.rename(pending)
                    self.assertTrue((ready.parent / "native-completed.json").exists())
                    with self.assertRaises(FileNotFoundError):
                        replay.assemble(plan, audio, index, root)
                    pending.rename(ready)
                    index["runner_sha256"] = sha(b"unfrozen runner")
                    with self.assertRaisesRegex(ValueError, "runtime identity"):
                        replay.assemble(plan, audio, index, root)
                    index["runner_sha256"] = request["runner_sha256"]
                    path = root / "MEROtone/request.json"
                    original = path.read_bytes()
                    mutation = json.loads(original)
                    loc = index["trials"]["MERO"]["tone"]
                    for key in (*metrics.RUNTIME_SCOPE_SHARED, "model_manifest_sha256", "schema"):
                        with self.subTest(key=key):
                            changed = dict(mutation, **{key: replay.SCHEMA if key == "schema" else sha(key.encode())})
                            raw = json.dumps(changed).encode()
                            path.write_bytes(raw)
                            loc["request_sha256"] = sha(raw)
                            with self.assertRaisesRegex(ValueError, "runtime (identity|schema)"):
                                replay.assemble(plan, audio, index, root)
                            with self.assertRaisesRegex(ValueError, "runtime (identity|schema)"):
                                replay.run(changed, sha(raw), plan, "MERO", second, other_manifest,
                                           self.runner, audio_file, root / "rejected", raw_request=raw)
                            self.assertFalse((root / "rejected").exists())
                    path.write_bytes(original)
                    loc["request_sha256"] = sha(original)
                else:
                    self.assertEqual({p.name for p in (root / "MEROtone").iterdir()},
                                     {"started.json", "returned.json", "model-manifest.json", "request.json",
                                      "scored-working-point.binding", "native-logits.f32", "native-scored-events.tsv"})
                for candidate in models:
                    self.assertTrue(result["replays"][candidate][0]["phrases"]["tone"])
                    self.assertEqual(result["replays"][candidate][1]["phrases"]["tone"], [])
                    self.assertEqual(result["replays"][candidate][0]["sessions"], {"silence": 0})
                    self.assertIsNone(result["replays"][candidate][0]["phrases"]["failed"])
                saved = root / "MEROtone/model-manifest.json"
                saved.write_text("{}")
                with self.assertRaisesRegex(ValueError, "registered file digest"):
                    replay.assemble(plan, audio, index, root)

    def test_unqualified_manifests_are_not_accepted_as_scored_models(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, model, _, _ = self.replay_fixture(Path(temp))
            changes = [dict(schema="english-kws-dual-track-v7-model-manifest-v1"),
                       dict(promotion_allowed=True), dict(synthetic_research_only=False),
                       dict(export_parity_passed=False), dict(keyword_id=2),
                       dict(export_parity=dict(model["export_parity"], allclose=False)),
                       dict(export_parity=dict(model["export_parity"], atol=1.0)),
                       *[{key: "0" * 64} for key in binding.PROVENANCE_FIELDS]]
            for change in changes:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    binding.validate_manifest(dict(model, **change))


class ScoredStatistics(unittest.TestCase):
    def test_calibration_cannot_freeze_a_known_slow_tail_or_empty_point(self):
        plan, receipt = fixture("calibration")
        plan["grid"] = [point(.5), point(1.0)]
        for candidate in metrics.TARGETS:
            template = receipt["replays"][candidate][0]
            runs = [dict(copy.deepcopy(template), parameters=p) for p in plan["grid"]]
            own = [r["id"] for r in plan["phrases"] if r["condition"] == candidate]
            for index, ident in enumerate(own):
                end = receipt["audio"][ident]["word_end_sample"]
                receipt["audio"][ident]["samples"] = end + 12000
                # Better median, but two late events make nearest-rank P95 exceed 500 ms.
                runs[0]["phrases"][ident] = [end + (9000 if index >= len(own) - 2 else 0)]
                runs[1]["phrases"][ident] = [end + 8000]
            receipt["replays"][candidate] = runs
        receipt["design_sha256"] = metrics.digest(plan)
        lock = metrics.calibrate(plan, receipt)
        self.assertTrue(lock["ready"])
        for candidate in metrics.TARGETS:
            self.assertEqual(lock["working_points"][candidate]["score_threshold"], 1.0)
            for row in plan["phrases"]:
                if row["condition"] == candidate:
                    receipt["replays"][candidate][1]["phrases"][row["id"]] = []
        self.assertFalse(metrics.calibrate(plan, receipt)["ready"])

    def test_versioned_points_preserve_poisson_and_match_window(self):
        cal, receipt = fixture("calibration")
        p = point()
        cal["grid"] = [p]
        for k in metrics.TARGETS:
            receipt["replays"][k] = [dict(receipt["replays"][k][0], parameters=p)]
        receipt["design_sha256"] = metrics.digest(cal)
        lock = metrics.calibrate(cal, receipt)
        self.assertEqual(lock["working_points"]["MERO"]["schema"], reference.POINT_SCHEMA)
        plan, replayed = fixture("locked", lock)
        for k in metrics.TARGETS:
            replayed["replays"][k][0]["parameters"] = p
        result = metrics.locked(plan, replayed, cal, receipt)
        self.assertEqual(result["numeric_comparison"], "no_difference_established")
        self.assertEqual(result["comparison"], "insufficient")
        self.assertAlmostEqual(result["candidates"]["MERO"]["applicable_upper_rate_per_hour"], .09222199, places=7)
        for row in plan["phrases"]:
            if row["condition"] == "MERO":
                outcome = replayed["audio"][row["id"]]
                outcome["samples"] = 20000
                replayed["replays"]["MERO"][0]["phrases"][row["id"]] = [15000]
        failed = metrics.locked(plan, replayed, cal, receipt)["candidates"]["MERO"]
        self.assertEqual(failed["verdict"], "failed")
        self.assertEqual(failed["raw_planned_target_trigger_rate"], 1.0)
        self.assertEqual(failed["effective_planned_target_trigger_rate"], 0.0)

    def test_scoped_calibration_lock_rejects_evaluation_runtime_changes(self):
        cal, receipt = fixture("calibration")
        p = point()
        cal["grid"] = [p]
        for k in metrics.TARGETS:
            receipt["replays"][k] = [dict(receipt["replays"][k][0], parameters=p)]
        scope = dict(schema=metrics.RUNTIME_SCOPE_SCHEMA,
                     **{k: sha(k.encode()) for k in metrics.RUNTIME_SCOPE_SHARED},
                     model_manifest_sha256={k: sha(k.encode()) for k in metrics.TARGETS})
        cal["runtime_scope"] = copy.deepcopy(scope)
        receipt["design_sha256"] = metrics.digest(cal)
        with self.assertRaisesRegex(ValueError, "runtime scope differs"):
            metrics.calibrate(cal, receipt)
        receipt["runtime_scope"] = copy.deepcopy(scope)
        lock = metrics.calibrate(cal, receipt)
        self.assertTrue(lock["ready"])
        self.assertEqual(lock["runtime_scope"], scope)
        plan, replayed = fixture("locked", lock)
        for k in metrics.TARGETS:
            replayed["replays"][k][0]["parameters"] = p
        plan["runtime_scope"] = copy.deepcopy(scope)
        replayed["runtime_scope"] = copy.deepcopy(scope)
        replayed["design_sha256"] = metrics.digest(plan)
        report = metrics.locked(plan, replayed, cal, receipt)
        self.assertFalse(report["promotion_allowed"])
        self.assertFalse(report["synthetic_research_qualified"])
        self.assertEqual(report["qualification_status"], "insufficient")
        for key in (*metrics.RUNTIME_SCOPE_SHARED, *metrics.TARGETS, None):
            with self.subTest(key=key):
                replan = copy.deepcopy(plan)
                rec = copy.deepcopy(replayed)
                if key is None:
                    del replan["runtime_scope"]
                    del rec["runtime_scope"]
                elif key in metrics.RUNTIME_SCOPE_SHARED:
                    replan["runtime_scope"][key] = sha(b"replacement")
                else:
                    replan["runtime_scope"]["model_manifest_sha256"][key] = sha(b"replacement")
                if key is not None:
                    rec["runtime_scope"] = copy.deepcopy(replan["runtime_scope"])
                rec["design_sha256"] = metrics.digest(replan)
                with self.assertRaisesRegex(ValueError, "runtime scope changed after calibration"):
                    metrics.locked(replan, rec, cal, receipt)

    def test_numeric_pass_cannot_self_grant_the_new_source_qualification(self):
        cal, receipt = fixture("calibration")
        parameters = point()
        cal["grid"] = [parameters]
        for candidate in metrics.TARGETS:
            receipt["replays"][candidate] = [dict(receipt["replays"][candidate][0], parameters=parameters)]
        receipt["design_sha256"] = metrics.digest(cal)
        lock = metrics.calibrate(cal, receipt)
        self.assertTrue(lock["ready"])
        self.assertFalse(lock["synthetic_research_qualified"])
        plan, replayed = fixture("locked", lock)
        for candidate in metrics.TARGETS:
            replayed["replays"][candidate][0]["parameters"] = parameters
        # Plausible-looking external hashes and flags are not verified admission.
        replayed["source_qualification"] = {"passed": True, "synthetic_research_qualified": True,
                                            "release_sha256": sha(b"caller invented release"),
                                            "non_target_hours": 40, "scene_exposure_passed": True}
        result = metrics.locked(plan, replayed, cal, receipt)
        self.assertEqual(result["qualification_reason"], "source_qualification_missing")
        self.assertFalse(result["synthetic_research_qualified"])
        self.assertFalse(result["promotion_allowed"])
        for candidate in metrics.TARGETS:
            self.assertEqual(result["candidates"][candidate]["numeric_verdict"], "passed")
            self.assertEqual(result["candidates"][candidate]["verdict"], "insufficient")
        replayed["replays"]["MERO"][0]["sessions"]["locked-s0"] = 1
        result = metrics.locked(plan, replayed, cal, receipt)
        self.assertEqual(result["candidates"]["MERO"]["numeric_verdict"], "failed")
        self.assertEqual(result["candidates"]["MERO"]["verdict"], "failed")
        self.assertEqual(result["comparison"], "insufficient")


if __name__ == "__main__":
    unittest.main()
