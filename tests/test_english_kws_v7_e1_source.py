"""Control/custody tests only: no TTS weights, ASR, training or acoustic claims."""
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

HERE = Path(__file__).resolve().parents[1] / "research/english_kws_v7/paired_source"
sys.path.insert(0, str(HERE))
import e1_experiment as e1
import e1_voxcpm as native


def pin(name):
    return hashlib.sha256(name.encode()).hexdigest()


def asset(path):
    return {"path": path, "sha256": pin(path)}


def fixture_config(stage="E1-A"):
    source_count = 2 if stage == "E1-A" else 12
    sources = [dict(source_id="source-" + str(i), origin="synthetic", neutral=True,
                    original_role="train" if stage == "E1-A" else "e1-confirmation",
                    prompt_text="Hello there. Good morning.", rights_ref="explicit test fixture only",
                    provenance_sha256=pin("provenance"), ancestor_ids=["root-" + str(i)],
                    wav=asset("/fixture/ref-" + str(i) + ".wav"), pcm_sha256=pin("pcm-" + str(i)))
               for i in range(source_count)]
    runtimes = []
    variants = [("py", "voxcpm-python", "F32"), ("f32", "voxcpm-cpp", "F32"), ("q8", "voxcpm-cpp", "Q8_0")]
    if stage == "E1-B":
        variants = [("py", "voxcpm-python", "F32"), ("hetero", "native-command", "F32")]
    for index, (rid, adapter, precision) in enumerate(variants):
        paths = ["/fixture/python", "/fixture/" + rid, "/fixture/" + rid + ".gguf"]
        paths += ["/fixture/model/" + n for n in ("config.json", "model.safetensors", "audiovae.pth", "tokenizer.json", "tokenizer_config.json")]
        runtime = dict(runtime_id=rid, adapter=adapter, engine_family="voxcpm" if rid != "hetero" else "hetero",
                       precision=precision, model_lineage_sha256=pin("voxcpm" if rid != "hetero" else "hetero"),
                       source_ids=[s["source_id"] for s in sources] if stage == "E1-A" else
                                  [s["source_id"] for s in sources[index*6:(index+1)*6]],
                       sample_rate=44100, frame_samples=7056, threads=2, cfg_value=2.0, inference_timesteps=10,
                       python="/fixture/python", assets=[asset(p) for p in paths],
                       model_dir="/fixture/model", code_root="/fixture/code", binary="/fixture/" + rid,
                       model="/fixture/" + rid + ".gguf")
        if rid == "hetero":
            runtime["command"] = ["/fixture/hetero"]
            runtime["native_programs"] = {key: "native:" + key for key in e1.read(e1.PROTOCOL)["conditions"] + ["PARTIAL_VOSEN"]}
        runtimes.append(runtime)
    return dict(schema="kws-e1-source-config-v1", stage=stage, study_id="TEST-FIXTURE-NOT-AN-EXPERIMENT",
                strict_synthetic_only=True, automatic_retries=0, reserved_ancestors=[], evidence_rule_sha256=pin("test-rule"),
                cap_ms=8000, ffmpeg=asset("/fixture/ffmpeg"), runtimes=runtimes, sources=sources,
                e1_a_summary_sha256=pin("test-summary"),
                budget=dict(waveforms=84 if stage == "E1-A" else 288, observer_calls=336 if stage == "E1-A" else 1152,
                            per_call_seconds=2, total_seconds=1000))


def pcm_wave(path, samples, rate=44100):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack("<h", 1000) * samples)


class E1SourceTests(unittest.TestCase):
    def test_a_full_factorial_and_shared_seeds(self):
        plan = e1.make_plan(fixture_config())
        self.assertEqual(len(plan["rows"]), 84)
        self.assertEqual(Counter(r["arm"] for r in plan["rows"]), {"phoneme": 72, "spelling": 12})
        seeds = {}
        for row in plan["rows"]:
            seeds.setdefault(row["source_id"], set()).add(row["native_seed"])
        self.assertTrue(all(len(v) == 1 for v in seeds.values()))
        self.assertFalse(plan["training_authority"])
        self.assertEqual(plan["evidence_rule_sha256"], pin("test-rule"))
        self.assertEqual([r["runtime_id"] for r in plan["rows"][:3]], ["py", "f32", "q8"])

    def test_b_preserves_24_per_condition_and_264_non_target_denominators(self):
        plan = e1.make_plan(fixture_config("E1-B"))
        counts = Counter(row["condition_id"] for row in plan["rows"])
        self.assertEqual(len(plan["rows"]), 288)
        self.assertEqual(set(counts.values()), {24})
        self.assertEqual(sum(n for c, n in counts.items() if c != "MERO"), 264)
        self.assertEqual(Counter(r["partial_family"] for r in plan["rows"] if r["condition_id"] == "PARTIAL"),
                         {"MERO": 12, "VOSEN": 12})

    def test_renaming_does_not_hide_clone_ancestry_or_reserved_references(self):
        config = fixture_config("E1-B")
        config["sources"][6]["ancestor_ids"] = config["sources"][0]["ancestor_ids"]
        with self.assertRaisesRegex(ValueError, "shared ancestor"):
            e1.make_plan(config)
        config = fixture_config()
        config["sources"][0]["original_role"] = "locked-test"
        with self.assertRaisesRegex(ValueError, "CAL/LOCKED"):
            e1.make_plan(config)
        config = fixture_config()
        config["reserved_ancestors"] = ["root-0"]
        with self.assertRaisesRegex(ValueError, "reserved source"):
            e1.make_plan(config)

    def test_matrix_and_observation_rule_cannot_change_after_freeze(self):
        plan = e1.make_plan(fixture_config())
        changed = copy.deepcopy(plan)
        changed["rows"].pop()
        with self.assertRaisesRegex(ValueError, "matrix changed"):
            e1.validate_plan(changed)
        config = fixture_config("E1-B")
        config["evidence_rule_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "observation rule"):
            e1.make_plan(config)

    def test_physical_cap_is_text_independent_and_exact(self):
        runtime = fixture_config()["runtimes"][0]
        self.assertEqual(e1.physical_cap_frames(8000, runtime), 50)
        with self.assertRaisesRegex(ValueError, "exactly representable"):
            e1.physical_cap_frames(8100, runtime)

    def test_actual_native_cap_and_waveform_geometry_reject_fake_header(self):
        plan = e1.make_plan(fixture_config())
        request = e1.make_request(plan, pin("plan"), plan["rows"][0])
        actual = native.identity(request)
        actual.update(input_ids=[1, 2], conditioning_ids=[3, 1, 2, 101],
                      native_seed=request["row"]["native_seed"], max_frames=50, generated_frames=5,
                      stop_step=4, reached_frame_limit=False, stop_ignored=False, sample_rate=44100, frame_samples=7056)
        waveform = dict(sample_rate=44100, samples=35280, rms=.1, peak=.2)
        e1.validate_actual(request, actual, waveform)
        actual["max_frames"] = 22  # The hidden old 6*token_count+10 cap.
        with self.assertRaisesRegex(ValueError, "text-derived cap"):
            e1.validate_actual(request, actual, waveform)
        actual["max_frames"] = 50
        waveform["sample_rate"] = 16000  # Relabeling a WAV header is not resampling.
        with self.assertRaisesRegex(ValueError, "waveform does not match"):
            e1.validate_actual(request, actual, waveform)

    def test_unknown_attempt_is_consumed_not_retried(self):
        plan = e1.make_plan(fixture_config())
        row = plan["rows"][0]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "attempts" / row["row_id"]
            folder.mkdir(parents=True)
            e1.write_once(folder / "started.json", dict(row_sha256=e1.digest(row), attempt=1))
            summary = e1.summarize(plan, temp)
            self.assertEqual((summary["attempted"], summary["unknown_consumed"], summary["not_run"]), (1, 1, 83))
            self.assertEqual(summary["charged_seconds"], 2)
            self.assertFalse(summary["acquisition_complete"])

    def test_timeout_kills_real_process_group_and_keeps_log(self):
        with tempfile.TemporaryDirectory() as temp:
            result = e1.run_process([sys.executable, "-c", "import time; print('started',flush=True); time.sleep(20)"],
                                    Path(temp) / "log", .1, dict(os.environ))
            self.assertTrue(result["timed_out"])
            self.assertNotEqual(result["returncode"], 0)
            self.assertIn("started", (Path(temp) / "log").read_text())

    def test_native_capture_requires_one_record(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            native.native_line('V7_DECODE {}\nV7_DECODE {}\n', 'V7_DECODE ')

    def test_hidden_text_cap_is_replaced_only_at_actual_boundary(self):
        class Mask:
            def bool(self):
                return self

        class Tensor:
            def __getitem__(self, _mask):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return [7, 8, 101]

        received = []

        def original(*_args, **kwargs):
            received.append(kwargs)
            yield "NONMODEL_TEST_RETURN"

        model = SimpleNamespace(_inference=original)
        capture, _ = native.install_inference_capture(model, 50, [7, 8, 101])
        options = dict(min_len=2, max_len=22, streaming=False, cfg_value=2.0, inference_timesteps=10)
        self.assertEqual(list(model._inference([Tensor()], [Mask()], **options)), ["NONMODEL_TEST_RETURN"])
        self.assertEqual(received[0]["max_len"], 50)
        self.assertEqual(capture["upstream_text_cap"], 22)
        self.assertEqual(received[0]["min_len"], 2)
        with self.assertRaisesRegex(ValueError, "extra native inference"):
            list(model._inference([Tensor()], [Mask()], **options))

    def test_venv_symlink_is_checked_by_target_bytes_without_resolving_launch_path(self):
        with tempfile.TemporaryDirectory() as temp:
            real, link = Path(temp) / "python-real", Path(temp) / "venv-python"
            real.write_bytes(b"NONEXECUTABLE_TEST_FIXTURE")
            link.symlink_to(real)
            registered = dict(path=str(link), sha256=e1.file_sha(real))
            self.assertEqual(e1.verify_asset(registered), link)
            real.write_bytes(b"CHANGED_TEST_FIXTURE")
            with self.assertRaisesRegex(ValueError, "asset bytes changed"):
                e1.verify_asset(registered)

    def test_receipt_recomputes_pcm_and_actual_request_and_rejects_tampering(self):
        plan = e1.make_plan(fixture_config())
        plan_sha = hashlib.sha256(e1.encoded(plan) + b"\n").hexdigest()
        row = plan["rows"][0]
        request = e1.make_request(plan, plan_sha, row)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "attempts" / row["row_id"]
            folder.mkdir(parents=True)
            e1.write_once(Path(temp) / "PLAN_BINDING.json", dict(plan_sha256=plan_sha))
            e1.write_once(folder / "request.json", request)
            e1.write_once(folder / "started.json", dict(plan_sha256=plan_sha, row_sha256=e1.digest(row),
                          request_sha256=e1.digest(request), attempt=1))
            e1.write_once(folder / "returned.json", dict(returncode=0, timed_out=False, attempt=1, elapsed_seconds=.1))
            actual = native.identity(request)
            actual.update(input_ids=[1, 2], conditioning_ids=[3, 1, 2, 101],
                          native_seed=row["native_seed"], max_frames=50, generated_frames=5,
                          stop_step=4, reached_frame_limit=False, stop_ignored=False,
                          sample_rate=44100, frame_samples=7056, native_stop_flags=[0, 0, 0, 0, 1])
            e1.write_once(folder / "actual_request.json", actual)
            pcm_wave(folder / "mother.wav", 35280)
            pcm_wave(folder / "observed.wav", 12800, 16000)
            e1.write_once(folder / "resample.json", dict(source_wav_sha256=e1.file_sha(folder / "mother.wav"),
                          result_wav_sha256=e1.file_sha(folder / "observed.wav"), ffmpeg_sha256=request["ffmpeg"]["sha256"]))
            receipt = e1.receipt_from_files(plan, plan_sha, temp, row)
            e1.write_once(folder / "receipt.json", receipt)
            self.assertEqual(e1.verify_receipt(plan, plan_sha, temp, row["row_id"]), receipt)
            actual["input_ids"][0] = 1234
            (folder / "actual_request.json").write_bytes(e1.encoded(actual) + b"\n")
            with self.assertRaisesRegex(ValueError, "receipt cannot be recomputed"):
                e1.verify_receipt(plan, plan_sha, temp, row["row_id"])
            actual["input_ids"][0] = 1
            (folder / "actual_request.json").write_bytes(e1.encoded(actual) + b"\n")
            original = (folder / "observed.wav").read_bytes()
            (folder / "observed.wav").write_bytes(original[:-2] + b"\x01\x00")
            with self.assertRaisesRegex(ValueError, "resample custody"):
                e1.verify_receipt(plan, plan_sha, temp, row["row_id"])

    def test_cpp_native_capture_rejects_self_consistent_adapter_token_relabel(self):
        plan = e1.make_plan(fixture_config())
        row = next(r for r in plan["rows"] if r["runtime_id"] == "f32")
        request = e1.make_request(plan, pin("plan"), row)
        runtime = request["runtime"]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            pcm_wave(folder / "mother.wav", 35280)
            wav = e1.wave_info(folder / "mother.wav")
            token_plan = dict(target_ids=[7, 8], conditioning_ids=[1, 7, 8, 101])
            e1.write_once(folder / "token-plan.json", token_plan)
            checked = dict(schema="voxcpm-research-checked-input-v1", **token_plan,
                           token_plan_sha256=e1.file_sha(folder / "token-plan.json"), actual_max_frames=50,
                           cap_rule="E1_UNIFORM_MAX_FRAMES", natural_stop_enabled=True)
            decode = dict(seed=row["native_seed"], target_tokens=2, max_frames=50, generated_frames=5,
                          stop_step=4, reached_frame_limit=False, stop_ignored=False)
            pins = {a["path"]: a["sha256"] for a in runtime["assets"]}
            acquisition = dict(schema="voxcpm-native-acquisition-v1", **token_plan, checked_token_input=checked,
                               decode=decode, binary_sha256=pins[runtime["binary"]], gguf_sha256=pins[runtime["model"]],
                               backend="cpu", prompt_pcm_sha256=request["source"]["pcm_sha256"],
                               effective_text_sha256=hashlib.sha256(row["input_text"].encode()).hexdigest(),
                               prompt_text_sha256=hashlib.sha256(request["source"]["prompt_text"].encode()).hexdigest(),
                               cfg_value=2.0, inference_timesteps=10, threads=2, mother_wav_sha256=wav["wav_sha256"],
                               mother_pcm_sha256=wav["pcm_sha256"], samples=wav["samples"], rate=44100, channels=1)
            (folder / "native.log").write_text("\n".join(marker + json.dumps(value) for marker, value in
                (("V7_TOKEN_INPUT ", checked), ("V7_DECODE ", decode), ("V7_NATIVE ", acquisition))) + "\n")
            actual = native.identity(request)
            actual.update(input_ids=[7, 8], conditioning_ids=token_plan["conditioning_ids"], native_seed=row["native_seed"],
                          **{k: v for k, v in decode.items() if k not in ("seed", "target_tokens")},
                          native_log_sha256=e1.file_sha(folder / "native.log"), token_plan_sha256=checked["token_plan_sha256"])
            e1.validate_cpp_capture(request, actual, folder, wav)
            actual["input_ids"] = [9, 8]
            with self.assertRaisesRegex(ValueError, "not bound to native tensors"):
                e1.validate_cpp_capture(request, actual, folder, wav)

    def test_reference_pair_rejects_changed_seed_without_invented_speaker_id(self):
        plan = e1.make_plan(fixture_config())
        request = e1.make_request(plan, pin("plan"), plan["rows"][0])
        first = native.identity(request)
        first.update(native_seed=42, max_frames=50, stop_ignored=False, input_ids=[1, 2], conditioning_ids=[3, 1, 2])
        second = copy.deepcopy(first)
        second["input_ids"] = [4, 5, 6]
        pair = e1.verify_reference_request_pair(first, second)
        self.assertFalse(pair["single_native_token_intervention_claimed"])
        second["native_seed"] = 43
        with self.assertRaisesRegex(ValueError, "non-phonetic control"):
            e1.verify_reference_request_pair(first, second)

    def test_original_wave_bytes_cannot_be_replaced_silently(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "native.wav"
            pcm_wave(path, 35280)
            first = e1.wave_info(path)
            pcm_wave(path, 35280, 16000)
            second = e1.wave_info(path)
            self.assertEqual(first["pcm_sha256"], second["pcm_sha256"])
            self.assertNotEqual(first["wav_sha256"], second["wav_sha256"])
            self.assertNotEqual(first["sample_rate"], second["sample_rate"])


if __name__ == "__main__":
    unittest.main()
