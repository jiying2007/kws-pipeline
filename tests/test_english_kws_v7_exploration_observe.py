"""Safety/accounting tests use no model loader and make zero neural calls."""
from pathlib import Path
import copy
import io
import json
import math
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7/exploration"))
import observe


class ObserverCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        raw = io.BytesIO()
        with wave.open(raw, "wb") as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000)
            out.writeframes(b"".join(struct.pack("<h", round(1200 * math.sin(i / 20))) for i in range(8000)))
        self.wav = raw.getvalue()
        (self.root / "audio.wav").write_bytes(self.wav)
        pcm = observe.pcm_bytes(self.wav)
        providers = {}
        for provider in observe.PROVIDERS:
            model_dir = self.root / provider
            model_dir.mkdir()
            names = (("model.safetensors", "config.json") if provider == "qwen" else
                     ("pytorch_model.bin", "config.json", "preprocessor_config.json", "vocab.json") if provider == "phoneme" else
                     ("small.pt",) if provider == "whisper" else ("native", "model.gguf"))
            assets = []
            for name in (*names, "python"):
                path = model_dir / name
                path.write_bytes(b"test-only-asset")
                assets.append({"path": str(path), "bytes": path.stat().st_size, "sha256": observe.file_sha(path)})
            providers[provider] = dict(model=observe.MODELS[provider],
                model_identity_sha256=observe.object_hash(observe.MODELS[provider]), decode_config=observe.DECODE[provider],
                python=str(model_dir / "python"), model_dir=str(model_dir), assets=assets,
                packages={"test-only-package": "1"}, threads=1)
            if provider == "whisper": providers[provider]["model_path"] = str(model_dir / "small.pt")
            if provider == "parakeet":
                providers[provider].update(binary=str(model_dir / "native"), model_path=str(model_dir / "model.gguf"))
        lock = dict(schema="kws-e1-observer-asset-lock-v1", providers=providers)
        ids = [f"{i:032x}" for i in range(84)]
        self.plan = dict(schema="kws-e1-observation-plan-v1", stage="E1-A", collector_sha256=observe.file_sha(observe.__file__),
            helper_sha256=observe.helper_pins(), generation_plan_sha256="a" * 64, evidence_rule_sha256="b" * 64,
            planned_rows=ids, rows=[dict(row_id=ids[0], wav_path="audio.wav", wav_sha256=observe.digest(self.wav),
                                     pcm_sha256=observe.digest(pcm), samples=8000)],
            asset_lock=lock, asset_lock_sha256=observe.object_hash(lock), automatic_retries=0, target_prompt_supplied=False,
            budget=dict(max_calls=4, per_call_seconds=1, initialization_seconds=2, total_seconds=3))
        self.calls = 0

    def tearDown(self):
        self.temp.cleanup()

    def backend(self, fail_forward=False, fail_capture=False):
        def prepare(pcm, wav, folder):
            self.assertEqual(observe.digest(pcm), self.plan["rows"][0]["pcm_sha256"])
            return pcm, {"test_only": True}
        def forward(pcm):
            self.calls += 1
            if fail_forward: raise RuntimeError("native test exception")
            return {"native_test_value": "unaltered"}
        def capture(value, folder):
            observe.put(folder / "native_return.json", observe.canonical(value))
            if fail_capture: raise RuntimeError("capture test exception")
            return {}
        return prepare, forward, capture

    def execute(self, name, backend):
        output = self.root / name
        output.mkdir()
        observe.execute_rows(self.root, self.plan, "c" * 64, "qwen", output, backend)
        return output / "rows" / self.plan["rows"][0]["row_id"]

    def test_input_validation_is_model_free_and_keeps_full_denominator(self):
        result = observe.preflight(self.root, self.plan)
        self.assertEqual(result["native_inference_calls"], 0)
        self.assertEqual(result["model_initializations"], 0)
        self.assertEqual(len(self.plan["planned_rows"]), 84)
        self.assertEqual(result["eligible_rows"], 1)

    def test_second_output_cannot_replay_same_source_attempt(self):
        first = self.execute("first", self.backend())
        second = self.execute("second", self.backend())
        self.assertEqual(self.calls, 1)
        self.assertTrue((first / "returned.json").is_file())
        failed = json.loads((second / "failed.json").read_bytes())
        self.assertEqual((failed["native_attempts"], failed["native_returns"]), (0, 0))

    def test_native_exception_is_started_without_return(self):
        folder = self.execute("native_failure", self.backend(fail_forward=True))
        self.assertEqual(self.calls, 1)
        self.assertTrue((folder / "NATIVE_STARTED.json").is_file())
        self.assertFalse((folder / "NATIVE_RETURNED.json").exists())
        failed = json.loads((folder / "failed.json").read_bytes())
        self.assertEqual((failed["native_attempts"], failed["native_returns"]), (1, 0))

    def test_capture_failure_preserves_true_native_return_count(self):
        folder = self.execute("capture_failure", self.backend(fail_capture=True))
        self.assertEqual(self.calls, 1)
        self.assertTrue((folder / "NATIVE_RETURNED.json").is_file())
        self.assertTrue((folder / "native_return.json").is_file())
        self.assertFalse((folder / "returned.json").exists())
        failed = json.loads((folder / "failed.json").read_bytes())
        self.assertEqual((failed["native_attempts"], failed["native_returns"]), (1, 1))

    def test_changed_pcm_is_rejected_before_native_start(self):
        (self.root / "audio.wav").write_bytes(self.wav[:-2] + b"\x01\x02")
        folder = self.execute("tamper", self.backend())
        self.assertEqual(self.calls, 0)
        self.assertFalse((folder / "NATIVE_STARTED.json").exists())

    def test_target_prompt_or_label_cannot_enter_native_roster(self):
        plan = copy.deepcopy(self.plan)
        plan["asset_lock"]["providers"]["qwen"]["decode_config"]["context"] = "wakeword"
        with self.assertRaisesRegex(ValueError, "UNPROMPTED"):
            observe.validate_plan(plan)
        plan = copy.deepcopy(self.plan)
        plan["rows"][0]["condition_id"] = "MERO"
        with self.assertRaisesRegex(ValueError, "UNLABELLED"):
            observe.validate_plan(plan)

    def test_helper_or_weight_tamper_fails_before_model_loading(self):
        plan = copy.deepcopy(self.plan)
        plan["helper_sha256"]["common.py"] = "d" * 64
        with self.assertRaisesRegex(ValueError, "HELPERS"):
            observe.validate_plan(plan)
        asset = self.plan["asset_lock"]["providers"]["qwen"]["assets"][0]
        Path(asset["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "ASSET_CHANGED"):
            observe.preflight(self.root, self.plan)

    def test_process_group_timeout_stops_actual_child_process(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"], start_new_session=True)
        try:
            observe.stop_process(child)
            self.assertIsNotNone(child.poll())
        finally:
            if child.poll() is None: child.kill()

    def test_timeout_kills_ignoring_grandchild_after_leader_exits(self):
        ready = self.root / "grandchild-ready"
        descendant = ("import os,signal,time; from pathlib import Path; "
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                      f"Path({str(ready)!r}).write_text(str(os.getpid())); time.sleep(30)")
        parent_code = ("import subprocess,sys,time; "
                       f"subprocess.Popen([sys.executable, '-c', {descendant!r}]); time.sleep(30)")
        parent = subprocess.Popen([sys.executable, "-c", parent_code], start_new_session=True)
        try:
            deadline = time.monotonic() + 3
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists())
            pid = int(ready.read_text())
            observe.stop_process(parent)
            deadline = time.monotonic() + 2
            stat = Path(f"/proc/{pid}/stat")
            while stat.exists() and stat.read_text().split()[2] != "Z" and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(not stat.exists() or stat.read_text().split()[2] == "Z")
        finally:
            try: os.killpg(parent.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            parent.wait(timeout=3)

    def test_failed_model_initialization_is_counted_without_forward(self):
        output = self.root / "initialization"
        qwen = output / "qwen"
        qwen.mkdir(parents=True)
        observe.write_once(qwen / "PROCESS_STARTED.json", {})
        observe.write_once(qwen / "MODEL_LOAD_STARTED.json", {"python_model_initialization_attempts": 1})
        result = observe.index(self.root, self.plan, output)
        self.assertEqual(result["provider_process_attempts"], 1)
        self.assertEqual(result["python_model_initialization_attempts"], 1)
        self.assertEqual(result["python_models_loaded"], 0)
        self.assertEqual(result["native_attempts"], 0)


if __name__ == "__main__":
    unittest.main()
