#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import wave
import unittest
from unittest import mock
import importlib.util
import contextlib
import io

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE_RATE_HZ = 16000
sys.path.insert(0, str(ROOT / "tools"))
from plan_far_stream import plan_stream_capacity  # noqa: E402


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_negative_wav(path: pathlib.Path, value: int = 0) -> None:
    samples = [value] * SAMPLE_RATE_HZ
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE_HZ)
        writer.writeframes(b"".join(struct.pack("<h", sample) for sample in samples))


def run_far(
    *,
    runner: pathlib.Path,
    model: pathlib.Path,
    pack: pathlib.Path,
    output: pathlib.Path,
    seed: int,
    negative_manifest: pathlib.Path | None = None,
) -> dict:
    command = [
        sys.executable,
        str(ROOT / "eval" / "long_far_stream.py"),
        "--runner",
        str(runner.resolve()),
        "--model",
        str(model),
        "--keywords",
        str(pack),
        "--seconds",
        "3",
        "--seed",
        str(seed),
        "--output-dir",
        str(output),
        "--max-far-per-hour",
        "0",
    ]
    if negative_manifest is not None:
        command.extend(
            [
                "--negative-manifest",
                str(negative_manifest),
                "--hard-negative-rate-per-minute",
                "60",
            ]
        )
    subprocess.check_call(command)
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


def run_eof_detection_capture(
    *,
    root: pathlib.Path,
    model: pathlib.Path,
    pack: pathlib.Path,
    output: pathlib.Path,
) -> dict:
    runner = root / "eof-detection-runner.py"
    runner.write_text(
        """#!/usr/bin/env python3
import json
import sys

data = sys.stdin.buffer.read()
print(
    json.dumps(
        {
            "recording": "eof-delayed-detection",
            "keyword_id": 2,
            "time_s": 1.5,
            "confidence": 0.875,
        },
        sort_keys=True,
    ),
    flush=True,
)
print(
    json.dumps(
        {
            "type": "stats",
            "recording": "eof-delayed-detection",
            "processed_samples": len(data) // 2,
        },
        sort_keys=True,
    ),
    flush=True,
)
""",
        encoding="utf-8",
    )
    runner.chmod(0o755)
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "eval" / "long_far_stream.py"),
            "--runner",
            str(runner.resolve()),
            "--model",
            str(model),
            "--keywords",
            str(pack),
            "--seconds",
            "4",
            "--seed",
            "408",
            "--output-dir",
            str(output),
            "--capture-context-seconds",
            "1",
            "--max-far-per-hour",
            "1000000",
        ]
    )
    return json.loads((output / "summary.json").read_text(encoding="utf-8"))


def annotate_far(
    *,
    domain_index: pathlib.Path,
    detections: pathlib.Path,
    injections: pathlib.Path,
    output: pathlib.Path,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "eval" / "annotate_far_detections.py"),
            "--domain-index",
            str(domain_index),
            "--detections",
            str(detections),
            "--injections",
            str(injections),
            "--output",
            str(output),
        ],
        check=False,
    )


def aggregate_far(
    *,
    outputs: list[pathlib.Path],
    target: pathlib.Path,
    min_injections: int,
    min_audio_seconds: float,
) -> tuple[int, dict]:
    command = [sys.executable, str(ROOT / "eval" / "aggregate_far.py")]
    for output in outputs:
        command.extend(["--summary", str(output / "summary.json")])
    command.extend(
        [
            "--output",
            str(target),
            "--confidence",
            "0.95",
            "--max-far-per-hour",
            "0",
            "--max-upper-bound-per-hour",
            "2000",
            "--min-hard-negative-injections",
            str(min_injections),
            "--min-hard-negative-audio-seconds",
            str(min_audio_seconds),
        ]
    )
    completed = subprocess.run(command, check=False)
    return completed.returncode, json.loads(target.read_text(encoding="utf-8"))


def check_raw_pcm_contract(root: pathlib.Path) -> None:
    """Test only raw CLI byte transport; stub every model/runtime operation."""
    import shutil

    compiler = shutil.which("cc")
    if compiler is None:
        raise RuntimeError("C compiler required for raw PCM input contract")
    root.mkdir()
    stub = root / "runtime_stub.c"
    stub.write_text(r'''#include "kws_pipeline/kws.h"
#include <stdio.h>
#include <string.h>
static uint64_t accepted = 0;
kws_status_t kws_model_open(const void *b, size_t n, kws_model_t *m) {
  (void)b; (void)n; memset(m, 0, sizeof(*m)); return KWS_OK;
}
kws_status_t kws_keyword_pack_open(const void *b, size_t n,
                                  const kws_model_t *m, kws_keyword_pack_t *p) {
  (void)b; (void)n; (void)m; memset(p, 0, sizeof(*p)); return KWS_OK;
}
size_t kws_engine_required_bytes(const kws_model_t *m) { (void)m; return 1u; }
kws_status_t kws_engine_init(void *a, size_t n, const kws_model_t *m,
                            const kws_config_t *c, kws_engine_t **e) {
  (void)n; (void)m; (void)c; *e = (kws_engine_t *)a; return KWS_OK;
}
kws_status_t kws_engine_set_keyword_pack(kws_engine_t *e,
                                        const kws_keyword_pack_t *p) {
  (void)e; (void)p; return KWS_OK;
}
uint64_t kws_engine_processed_samples(const kws_engine_t *e) {
  (void)e; return accepted;
}
kws_status_t kws_engine_accept_pcm16(kws_engine_t *e, const int16_t *s, size_t n,
                                    kws_detection_t *d, int *hit) {
  const unsigned char *bytes = (const unsigned char *)(const void *)s;
  (void)e; accepted += n; *hit = 1;
  d->keyword_id = 7u; d->end_sample = accepted; d->confidence = 0.75f;
  fputs("TEST_ONLY_PCM ", stderr);
  for (size_t i = 0; i < n * sizeof(*s); ++i) fprintf(stderr, "%02x", bytes[i]);
  fputc('\n', stderr); return KWS_OK;
}
''', encoding="utf-8")
    fault = root / "read_error.c"
    fault.write_text(r'''#include <stdio.h>
static int failed = 0;
static int calls = 0;
static size_t input_read(void *p, size_t size, size_t count, FILE *stream) {
  if (stream == stdin && ++calls == FAIL_CALL) { failed = 1; return 0u; }
  return fread(p, size, count, stream);
}
static int input_error(FILE *stream) {
  return stream == stdin && failed ? 1 : ferror(stream);
}
#define fread input_read
#define ferror input_error
''' + '#include ' + json.dumps(str(ROOT / "tools/kws_raw_stream.c")) + '\n',
                     encoding="utf-8")
    binaries = {}
    for name, fail_call in (("normal", 0), ("early-error", 1), ("late-error", 2)):
        binary = root / name
        source = ROOT / "tools/kws_raw_stream.c" if fail_call == 0 else fault
        command = [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                   "-I", str(ROOT / "include"), "-I", str(ROOT / "tools"),
                   f"-DFAIL_CALL={fail_call}", str(source), str(ROOT / "tools/tool_io.c"),
                   str(stub), "-o", str(binary)]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=30, check=False)
        (root / (name + "-compile.json")).write_text(json.dumps({
            "command": command, "exitcode": result.returncode,
            "stdout": result.stdout.decode(), "stderr": result.stderr.decode()}, indent=2))
        if result.returncode != 0:
            raise RuntimeError("raw PCM contract fixture compile failed: " + result.stderr.decode())
        binaries[name] = binary
    # These arbitrary bytes are accepted only by the test stubs, never a model loader.
    for name in ("model-stub-argument", "pack-stub-argument"):
        (root / name).write_bytes(b"test argument, not a model\n")
    cases = [(f"bytes-{n}", n, "normal", False) for n in
             (0, 1, 2, 3, 638, 639, 640, 641, 642, 643, 1280, 1281, 1282)]
    cases += [("fragmented-even", 642, "normal", True),
              ("fragmented-odd", 641, "normal", True),
              ("early-error", 640, "early-error", False),
              ("late-error", 1280, "late-error", False)]
    records, failures = [], []
    for name, size, variant, fragmented in cases:
        data = bytes(i % 251 for i in range(size))
        (root / (name + ".raw")).write_bytes(data)
        command = [str(binaries[variant]), str(root / "model-stub-argument"),
                   str(root / "pack-stub-argument"), "stdio-contract"]
        if fragmented:
            process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                for start, end in ((0, 1), (1, 3), (3, 319), (319, size)):
                    process.stdin.write(data[start:end])
                    process.stdin.flush()
                process.stdin.close()
                process.stdin = None
                stdout, stderr = process.communicate(timeout=5)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
            code = process.returncode
        else:
            result = subprocess.run(command, input=data, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, timeout=5, check=False)
            code, stdout, stderr = result.returncode, result.stdout, result.stderr
        record = {"case": name, "command": command, "input_bytes": size,
                  "input_sha256": hashlib.sha256(data).hexdigest(), "exitcode": code,
                  "stdout": stdout.decode(), "stderr": stderr.decode()}
        records.append(record)
        try:
            valid = size % 2 == 0 and variant == "normal"
            if (code == 0) != valid:
                raise RuntimeError("incorrect success/failure exit status")
            pcm = [bytes.fromhex(line.split(" ", 1)[1]) for line in stderr.decode().splitlines()
                   if line.startswith("TEST_ONLY_PCM ")]
            all_events = [json.loads(line) for line in stdout.splitlines()]
            stats = [row for row in all_events if row.get("type") == "stats"]
            events = [row for row in all_events if row.get("type") != "stats"]
            if valid:
                if len(stats) != 1:
                    raise RuntimeError("successful runner must emit exactly one stats record")
                accepted_samples = sum(len(block) // 2 for block in pcm)
                if stats[0].get("processed_samples") != accepted_samples:
                    raise RuntimeError("stats.processed_samples != accepted samples")
            elif stats:
                raise RuntimeError("failed runner must not emit stats")
            if variant == "early-error":
                expected_chunks = []
            elif variant == "late-error":
                expected_chunks = [data[:640]]
            else:
                accepted_bytes = size if valid else size // 640 * 640
                expected_chunks = [data[i:i + 640] for i in range(0, accepted_bytes, 640)]
            # Reject the current malformed block before feeding any of its bytes;
            # previously completed blocks and their streamed events are not rolled back.
            if pcm != expected_chunks:
                raise RuntimeError("accepted PCM bytes/chunk sizes changed or malformed tail was fed")
            if not valid and not any(message in stderr for message in
                                     (b"raw PCM input error", b"partial PCM16 sample")):
                raise RuntimeError("missing malformed-input/read-error diagnostic")
            if len(events) != len(pcm):
                raise RuntimeError("test-only streaming detection count changed")
            samples = 0
            for event, block in zip(events, pcm):
                samples += len(block) // 2
                if event != {"recording": "stdio-contract", "keyword_id": 7,
                             "time_s": float(f"{samples / SAMPLE_RATE_HZ:.6f}"), "confidence": 0.75}:
                    raise RuntimeError("streaming detection receipt changed")
        except (ValueError, RuntimeError) as exc:
            failures.append(name + ": " + str(exc))
    (root / "results.json").write_text(json.dumps({"cases": records, "failures": failures}, indent=2))
    print(f"raw PCM input contract: {len(cases)} cases; failures={failures}")
    if failures:
        raise RuntimeError("raw PCM input contract failed")


class AttributionEndpointTests(unittest.TestCase):
    """Strict JSON metadata CLI checks; no audio, runner, model or training."""

    def run_metadata(self, intervals, times, *, error=None, raw_detections=None):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            domains, injections = [], []
            for index, (start, duration) in enumerate(intervals):
                source = str(root / f"metadata-only-{index}.wav")
                digest = hashlib.sha256(f"metadata-only-{index}".encode()).hexdigest()
                domains.append({"path": source, "wav_sha256": digest})
                injections.append({"start_second": start, "source_seconds": duration,
                                   "source_path": source, "source_sha256": digest,
                                   "gain": 0.9, "coverage_required": False})
            detections = [{"time_s": t, "keyword_id": 2, "confidence": 0.5} for t in times]
            for name, rows in (("domains", domains), ("injections", injections),
                               ("detections", detections)):
                text = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
                if name == "detections" and raw_detections is not None:
                    text = raw_detections
                (root / f"{name}.jsonl").write_text(text, encoding="utf-8")
            inputs = [root / f"{name}.jsonl" for name in ("domains", "injections", "detections")]
            before = [path.read_bytes() for path in inputs]
            output = root / "attributed.jsonl"
            optimization = ["-" + "O" * sys.flags.optimize] if sys.flags.optimize else []
            command = [sys.executable, "-S", "-B", *optimization,
                       str(ROOT / "eval/annotate_far_detections.py"),
                       "--domain-index", str(inputs[0]), "--injections", str(inputs[1]),
                       "--detections", str(inputs[2]), "--output", str(output)]
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=10, check=False)
            self.assertEqual([path.read_bytes() for path in inputs], before)
            self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
            if error:
                self.assertIn(error, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertFalse(output.exists())
                return [], None
            self.assertEqual(result.stderr, "")
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            summary = json.loads(output.with_suffix(".summary.json").read_text())
            self.assertEqual(json.loads(result.stdout), summary)
            self.assertEqual([row["detection"] for row in rows], detections)
            self.assertEqual(summary["detections"], len(times))
            return rows, summary

    def check_sources(self, rows, active, previous, following):
        for field, expected in (("active_injection", active),
                                ("previous_injection", previous),
                                ("next_injection", following)):
            self.assertEqual([None if row[field] is None else row[field]["index"]
                              for row in rows], expected, field)

    def test_strict_half_open_ulp_and_microsecond_neighbors(self):
        end = 1.265
        times = [math.nextafter(end, -math.inf), end, math.nextafter(end, math.inf),
                 end - 0.000001, end + 0.000001]
        rows, summary = self.run_metadata([(1, 0.265)], times)
        self.check_sources(rows, [0, None, None, 0, None],
                           [None, 0, 0, None, 0], [None] * 5)
        self.assertEqual(rows[1]["seconds_since_previous_end"], 0.0)
        self.assertEqual(summary["active_source_attributions"], 2)
        self.assertEqual(summary["unattributed_detections"], 3)

    def test_non_six_decimal_non_sample_grid_inputs(self):
        start, duration, end = 0.123456789012, 0.0000001234567, 0.1234569124687
        times = [math.nextafter(start, -math.inf), start,
                 math.nextafter(end, -math.inf), end, math.nextafter(end, math.inf)]
        rows, _ = self.run_metadata([(start, duration)], times)
        self.check_sources(rows, [None, 0, 0, None, None],
                           [None, None, None, 0, 0], [0, None, None, None, None])
        self.assertEqual(rows[1]["active_injection"]["start_second"], start)
        self.assertEqual(rows[1]["active_injection"]["source_seconds"], duration)
        self.assertEqual(rows[1]["active_injection"]["end_second"], end)

    def test_adjacent_sources_keep_boundary_order(self):
        end = 1.265
        rows, _ = self.run_metadata([(1, 0.265), (end, 0.5)],
                                    [math.nextafter(end, -math.inf), end,
                                     math.nextafter(end, math.inf), 1.765])
        self.check_sources(rows, [0, 1, 1, None], [None, 0, 0, 1], [1, None, None, None])
        self.assertEqual(rows[1]["seconds_since_previous_end"], 0.0)

    def test_existing_overlap_policy_and_ambiguity(self):
        self.run_metadata([(1, 0.265), (1.2649, 0.5)], [1.3],
                          error="hard-negative injection intervals overlap")
        # Existing normalization tolerates <1e-9 overlap, but membership remains
        # strictly half-open and still rejects a detection in both intervals.
        intervals = [(1, 0.265), (1.265 - 5e-10, 0.5)]
        rows, _ = self.run_metadata(intervals, [1.3])
        self.check_sources(rows, [1], [0], [None])
        self.run_metadata(intervals, [1.265 - 2e-10],
                          error="maps to overlapping active injections")

    def test_integer_legacy_control(self):
        rows, summary = self.run_metadata([(1, 1)], [0.5, 1, 1.5, 2, 2.5])
        self.check_sources(rows, [None, 0, 0, None, None],
                           [None, None, None, 0, 0], [0, None, None, None, None])
        self.assertEqual(rows[3]["seconds_since_previous_end"], 0.0)
        self.assertEqual(summary["active_source_attributions"], 2)

    def test_positive_finite_overflow_legacy_branches(self):
        rows, summary = self.run_metadata([(1e308, 1e308)], [])
        self.assertEqual(rows, [])
        self.assertEqual(summary["injections"], 1)
        self.assertEqual(summary["active_source_attributions"], 0)
        self.run_metadata([(1e308, 1e308)], [1e308],
                          error="Out of range float values are not JSON compliant")

    def test_generator_seconds_and_raw_cli_time_format(self):
        source_frames, start, rate = 4240, 1, 16000
        end_sample = start * rate + source_frames
        self.assertEqual((end_sample - 400) % 320, 0)
        # Match the public generator's duration ratio and raw CLI's %.6f wire
        # format; this test does not execute the generator or model runtime.
        wire_time = format(end_sample / rate, ".6f")
        raw = '{"keyword_id":2,"confidence":0.5,"time_s":' + wire_time + '}\n'
        rows, summary = self.run_metadata([(start, source_frames / rate)],
                                          [float(wire_time)], raw_detections=raw)
        self.check_sources(rows, [None], [0], [None])
        self.assertEqual(rows[0]["seconds_since_previous_end"], 0.0)
        self.assertEqual(summary["unattributed_detections"], 1)


    def run_path_case(self, *, target=None, source_index=0, kind="direct",
                      existing=False, missing=False):
        # JSON metadata only: no WAV, runtime, model or training is invoked.
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "sub").mkdir()
            output = root / "out.jsonl"
            if kind == "relative":
                output = root / "sub" / ".." / "out.jsonl"
            summary = output.with_suffix(".summary.json")
            inputs = [root / name for name in
                      ("domains.jsonl", "detections.jsonl", "injections.jsonl")]
            if target in ("output", "summary") and kind in ("direct", "relative"):
                inputs[source_index] = (output if target == "output" else summary).resolve()
            source = str(root / "metadata-only.wav")
            values = [{"path": source, "wav_sha256": "0" * 64},
                      {"time_s": 0.2, "keyword_id": 2},
                      {"start_second": 0, "source_seconds": 1,
                       "source_path": source, "source_sha256": "0" * 64, "gain": 1}]
            for path, value in zip(inputs, values):
                path.write_text(json.dumps(value) + "\n", encoding="utf-8")
            if target in ("output", "summary") and kind in ("symlink", "hardlink"):
                link = output if target == "output" else summary
                if kind == "symlink":
                    link.symlink_to(inputs[source_index])
                else:
                    link.hardlink_to(inputs[source_index])
            if target == "each-other":
                if kind != "dangling":
                    summary.write_text("summary sentinel\n", encoding="utf-8")
                if kind in ("symlink", "dangling"):
                    output.symlink_to(summary)
                else:
                    output.hardlink_to(summary)
            if existing:
                for path in (output, summary):
                    if not path.exists():
                        path.write_text("independent output sentinel\n", encoding="utf-8")
            if missing:
                inputs[source_index].unlink()
            paths = list(dict.fromkeys([*inputs, output, summary]))
            before = {path: path.read_bytes() if path.exists() else None for path in paths}
            optimization = ["-" + "O" * sys.flags.optimize] if sys.flags.optimize else []
            command = [sys.executable, "-S", "-B", *optimization,
                       str(ROOT / "eval/annotate_far_detections.py"),
                       "--domain-index", str(inputs[0]), "--detections", str(inputs[1]),
                       "--injections", str(inputs[2]), "--output", str(output)]
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=10, check=False)
            rejected = target is not None or missing
            self.assertEqual(result.returncode, 2 if rejected else 0, result.stderr)
            if rejected:
                self.assertEqual(result.stdout, "")
                self.assertNotIn("Traceback", result.stderr)
                if target is not None:
                    self.assertIn("alias", result.stderr)
                self.assertEqual(
                    {path: path.read_bytes() if path.exists() else None for path in paths},
                    before,
                )
            else:
                self.assertEqual(result.stderr, "")
                self.assertEqual([path.read_bytes() for path in inputs],
                                 [before[path] for path in inputs])
                rows = [json.loads(line) for line in output.read_text().splitlines()]
                report = json.loads(summary.read_text())
                self.assertEqual(rows[0]["detection"], values[1])
                self.assertEqual(report["active_source_attributions"], 1)
                self.assertEqual(json.loads(result.stdout), report)

    def test_output_input_aliases_preserve_all_existing_bytes(self):
        for index in range(3):
            for kind in ("direct", "relative", "symlink", "hardlink"):
                for existing in (False, True):
                    with self.subTest(index=index, kind=kind, existing=existing):
                        self.run_path_case(target="output", source_index=index,
                                           kind=kind, existing=existing)

    def test_summary_input_aliases_preserve_all_existing_bytes(self):
        for index in range(3):
            for kind in ("direct", "relative", "symlink", "hardlink"):
                for existing in (False, True):
                    with self.subTest(index=index, kind=kind, existing=existing):
                        self.run_path_case(target="summary", source_index=index,
                                           kind=kind, existing=existing)

    def test_outputs_cannot_alias_each_other(self):
        for kind in ("symlink", "hardlink", "dangling"):
            with self.subTest(kind=kind):
                self.run_path_case(target="each-other", kind=kind)

    def test_independent_new_and_existing_outputs_keep_legacy_success(self):
        for existing in (False, True):
            for kind in ("direct", "relative"):
                with self.subTest(existing=existing, kind=kind):
                    self.run_path_case(existing=existing, kind=kind)

    def test_missing_input_preserves_existing_outputs(self):
        for index in range(3):
            with self.subTest(index=index):
                self.run_path_case(source_index=index, missing=True, existing=True)


class CaptureContextPreflightTests(unittest.TestCase):
    """CLI preflight only: Popen is always replaced; no runner or model executes."""

    def run_preflight(self, value, *, existing=False):
        spec = importlib.util.spec_from_file_location(
            "far_context_preflight", ROOT / "eval" / "long_far_stream.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as td:
            output = pathlib.Path(td) / "output"
            if existing:
                output.mkdir()
                (output / "retained.txt").write_bytes(b"existing evidence\n")
            argv = ["long_far_stream.py", "--runner", "unused-runner",
                    "--model", "unused-model", "--keywords", "unused-pack",
                    "--seconds", "1", "--output-dir", str(output),
                    "--capture-context-seconds=" + value]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(module.subprocess, "Popen",
                                      side_effect=RuntimeError("mock launch boundary")) as launch, \
                    contextlib.redirect_stderr(io.StringIO()) as error:
                try:
                    module.main()
                except SystemExit as exc:
                    outcome = ("exit", exc.code)
                except RuntimeError as exc:
                    outcome = ("boundary", str(exc))
                else:
                    self.fail("preflight unexpectedly returned")
            if existing:
                self.assertEqual((output / "retained.txt").read_bytes(), b"existing evidence\n")
                self.assertEqual(sorted(p.name for p in output.iterdir()), ["retained.txt"])
            return outcome, launch.call_count, output.exists(), error.getvalue()

    def test_invalid_capture_context_rejected_before_output_or_runner(self):
        for value in ("nan", "NaN", "+nan", "-nan", "inf", "-inf", "-0.1", "10.1"):
            for existing in (False, True):
                with self.subTest(value=value, existing=existing):
                    outcome, calls, exists, error = self.run_preflight(value, existing=existing)
                    self.assertEqual(outcome, ("exit", 2))
                    self.assertEqual(calls, 0)
                    self.assertEqual(exists, existing)
                    self.assertIn("--capture-context-seconds must be in [0,10]", error)

    def test_valid_capture_context_preserves_launch_boundary(self):
        for value in ("0", "-0", "2", "10"):
            with self.subTest(value=value):
                outcome, calls, exists, error = self.run_preflight(value)
                self.assertEqual(outcome, ("boundary", "mock launch boundary"))
                self.assertEqual(calls, 1)
                self.assertTrue(exists)
                self.assertEqual(error, "")
        print("capture-context preflight: 16 rejected + 4 valid mock cases passed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=pathlib.Path)
    parser.add_argument("--attribution-metadata-only", action="store_true")
    args = parser.parse_args()
    if not args.attribution_metadata_only and args.runner is None:
        parser.error("--runner is required unless --attribution-metadata-only is set")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AttributionEndpointTests)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CaptureContextPreflightTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != 14 or result.skipped or not result.wasSuccessful():
        raise RuntimeError("attribution endpoint metadata regression failed")
    if args.attribution_metadata_only:
        print("test_long_far: attribution metadata only; full FAR/runtime not run")
        return 0

    from qualification_fixture import write_model, write_pack, write_tokens

    workflow = (ROOT / ".github" / "workflows" / "model-training.yml").read_text(encoding="utf-8")
    far_gate = (ROOT / "eval" / "run_continuous_far_gate.py").read_text(encoding="utf-8")
    nightly = (ROOT / ".github" / "workflows" / "far-nightly.yml").read_text(encoding="utf-8")
    assert "eval/run_continuous_far_gate.py" in workflow
    for needle in (
        "eval/annotate_far_detections.py",
        "build/nightly-domain/domain-index.jsonl",
        'build/far-run-$seed/detection-source-map.jsonl',
        "Attribute every FAR detection to injected source metadata",
    ):
        assert needle in nightly, f"nightly FAR evidence workflow missing {needle!r}"
    for needle in (
        "tools/plan_far_stream.py",
        'stream_root / "plan.json"',
        'stream_seconds = int(plan["planned_seconds"])',
        '"coverage-capacity-v1"',
        '"capacity_plan_sha256"',
        '"required_start_stride_seconds"',
        '"false_accepts"',
        '"far_per_hour"',
        '"full_negative_manifest_coverage"',
        '"semantic-negative-boundary-v1"',
    ):
        assert needle in far_gate, f"staged continuous FAR gate missing {needle!r}"

    # Regression for model-training #134. The selected active FAR cohort grew to
    # 352 clips and included a 2.318375 s clip. long_far_stream protects clip
    # occupancy using ceil(duration)=3 s, so the old fixed 900 s stream cannot
    # schedule all clips even once. Capacity planning must scale the stream while
    # preserving both the 2 s semantic boundary and >=8 payloads/min contract.
    capacity = plan_stream_capacity(
        [2.318375] + [1.0] * 351,
        baseline_seconds=900,
        minimum_payload_gap_seconds=2.0,
        minimum_payload_rate_per_minute=8.0,
    )
    assert capacity["negative_manifest_clips"] == 352
    assert capacity["coverage_injections"] == 352
    assert capacity["max_clip_span_seconds"] == 3
    assert capacity["required_start_stride_seconds"] == 5
    assert capacity["minimum_coverage_seconds"] == 1758
    assert capacity["planned_seconds"] == 1758
    assert capacity["planned_seconds"] > 900
    assert capacity["planned_payload_rate_per_minute"] >= 8.0

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        check_raw_pcm_contract(root / "raw-pcm-contract")
        tokens = root / "tokens.txt"
        _, fingerprint = write_tokens(tokens)
        model = root / "model.kwm"
        pack = root / "keywords.kwk"
        write_model(model, fingerprint)
        write_pack(pack, fingerprint)

        output = root / "far"
        summary = run_far(runner=args.runner, model=model, pack=pack, output=output, seed=404)
        assert summary["schema_version"] == 2
        assert summary["qualified"] is True
        assert summary["seconds"] == 3
        assert summary["false_accepts"] == 0
        assert summary["far_per_hour"] == 0.0
        assert summary["hard_negative_injections"] == 0
        assert summary["negative_manifest_sha256"] is None
        assert summary["negative_manifest_clips"] == 0
        assert summary["unique_hard_negative_clips_injected"] == 0
        assert summary["min_hard_negative_injections_per_clip"] == 0
        assert summary["min_observed_hard_negative_injections_per_clip"] == 0
        assert summary["full_negative_manifest_coverage"] is True
        assert summary["coverage_forced_injections"] == 0
        assert summary["coverage_hard_negative_gain"] is None
        assert sum(summary["profile_seconds"].values()) == 3
        assert (output / "detections.jsonl").read_text(encoding="utf-8") == ""

        # A runner may deliver its final detection only after stdin closes. The
        # capture contract must not depend on reader-thread timing or the live
        # in-memory history window: post-hoc spool materialization must still
        # retain the exact requested context around that detection.
        late_output = root / "far-eof-detection"
        late_summary = run_eof_detection_capture(
            root=root,
            model=model,
            pack=pack,
            output=late_output,
        )
        assert late_summary["qualified"] is True
        assert late_summary["false_accepts"] == 1
        late_detections = [
            json.loads(line)
            for line in (late_output / "detections.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(late_detections) == 1
        late_captures = [
            json.loads(line)
            for line in (late_output / "captures.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(late_captures) == 1
        late_capture = late_captures[0]
        assert late_capture["keyword_id"] == 2
        assert late_capture["time_s"] == 1.5
        assert late_capture["start_sample"] == SAMPLE_RATE_HZ // 2
        assert late_capture["end_sample"] == 5 * SAMPLE_RATE_HZ // 2
        assert late_capture["requested_start_sample"] == SAMPLE_RATE_HZ // 2
        assert late_capture["requested_end_sample"] == 5 * SAMPLE_RATE_HZ // 2
        assert late_capture["context_truncated_before"] is False
        assert late_capture["context_truncated_after"] is False
        capture_path = pathlib.Path(late_capture["path"])
        assert capture_path.is_file()
        assert late_capture["sha256"] == sha256_file(capture_path)
        with wave.open(str(capture_path), "rb") as reader:
            assert reader.getnchannels() == 1
            assert reader.getframerate() == SAMPLE_RATE_HZ
            assert reader.getsampwidth() == 2
            assert reader.getnframes() == 2 * SAMPLE_RATE_HZ
        assert not (root / ".far-eof-detection-capture-spool.pcm16le").exists()

        negative_wav = root / "hard-negative.wav"
        write_negative_wav(negative_wav)
        negative_manifest = root / "hard-negatives.tsv"
        negative_manifest.write_text(f"{negative_wav.resolve()}\t1 2\n", encoding="utf-8")

        stressed_outputs = [root / "far-stress-a", root / "far-stress-b"]
        stressed = [
            run_far(
                runner=args.runner,
                model=model,
                pack=pack,
                output=stressed_outputs[0],
                seed=405,
                negative_manifest=negative_manifest,
            ),
            run_far(
                runner=args.runner,
                model=model,
                pack=pack,
                output=stressed_outputs[1],
                seed=406,
                negative_manifest=negative_manifest,
            ),
        ]
        for item, path in zip(stressed, stressed_outputs):
            assert item["schema_version"] == 2
            assert item["qualified"] is True
            assert item["false_accepts"] == 0
            assert item["hard_negative_rate_per_minute"] == 60.0
            assert item["hard_negative_injections"] == 3
            assert item["hard_negative_audio_seconds"] == 3.0
            assert item["negative_manifest_sha256"] == sha256_file(negative_manifest)
            assert item["negative_manifest_clips"] == 1
            assert item["unique_hard_negative_clips_injected"] == 1
            assert item["min_hard_negative_injections_per_clip"] == 1
            assert item["min_observed_hard_negative_injections_per_clip"] == 3
            assert item["full_negative_manifest_coverage"] is True
            assert item["coverage_forced_injections"] == 1
            assert item["coverage_hard_negative_gain"] == 0.90
            injections = (path / "hard-negative-injections.jsonl").read_text(encoding="utf-8").splitlines()
            assert len(injections) == 3
            parsed = [json.loads(line) for line in injections]
            assert sum(bool(row["coverage_required"]) for row in parsed) == 1

        coverage_wav_a = root / "coverage-negative-a.wav"
        coverage_wav_b = root / "coverage-negative-b.wav"
        write_negative_wav(coverage_wav_a, 0)
        write_negative_wav(coverage_wav_b, 64)
        coverage_manifest = root / "coverage-hard-negatives.tsv"
        coverage_manifest.write_text(
            f"{coverage_wav_a.resolve()}\t1 2\n{coverage_wav_b.resolve()}\t2 1\n",
            encoding="utf-8",
        )
        coverage_output = root / "far-coverage"
        coverage_summary = run_far(
            runner=args.runner,
            model=model,
            pack=pack,
            output=coverage_output,
            seed=407,
            negative_manifest=coverage_manifest,
        )
        assert coverage_summary["qualified"] is True
        assert coverage_summary["negative_manifest_clips"] == 2
        assert coverage_summary["unique_hard_negative_clips_injected"] == 2
        assert coverage_summary["min_hard_negative_injections_per_clip"] == 1
        assert coverage_summary["min_observed_hard_negative_injections_per_clip"] == 1
        assert coverage_summary["full_negative_manifest_coverage"] is True
        assert coverage_summary["coverage_forced_injections"] == 2
        assert coverage_summary["hard_negative_injections"] == 2
        assert coverage_summary["hard_negative_audio_seconds"] == 2.0
        coverage_rows = [
            json.loads(line)
            for line in (coverage_output / "hard-negative-injections.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert all(bool(row["coverage_required"]) for row in coverage_rows)
        assert {row["source_sha256"] for row in coverage_rows} == {
            sha256_file(coverage_wav_a),
            sha256_file(coverage_wav_b),
        }

        attribution_domain = root / "domain-index.jsonl"
        attribution_domain.write_text(
            json.dumps(
                {
                    "kind": "confusable",
                    "family_id": 5,
                    "keyword_id": 2,
                    "tokens": ["xiao3", "wo1", "xiao3", "ni3"],
                    "target_ids": [],
                    "path": str(negative_wav.resolve()),
                    "wav_sha256": sha256_file(negative_wav),
                    "source_path": str(negative_wav.resolve()),
                    "source_wav_sha256": sha256_file(negative_wav),
                    "scene_seed": 123,
                    "scene": {"distance_band": "near"},
                    "domain_id": "fixture-domain",
                    "split": "qualification",
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        attribution_detections = root / "detections.jsonl"
        attribution_detections.write_text(
            "\n".join(
                [
                    json.dumps(
                        {"time_s": 1.25, "keyword_id": 2, "confidence": 0.95},
                        sort_keys=True,
                    ),
                    json.dumps(
                        {"time_s": 2.25, "keyword_id": 2, "confidence": 0.60},
                        sort_keys=True,
                    ),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        attribution_injections = root / "injections.jsonl"
        attribution_injections.write_text(
            json.dumps(
                {
                    "start_second": 1,
                    "source_path": str(negative_wav.resolve()),
                    "source_sha256": sha256_file(negative_wav),
                    "source_seconds": 1.0,
                    "gain": 0.9,
                    "coverage_required": True,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        attribution_output = root / "detection-source-map.jsonl"
        completed = annotate_far(
            domain_index=attribution_domain,
            detections=attribution_detections,
            injections=attribution_injections,
            output=attribution_output,
        )
        assert completed.returncode == 0
        attributed = [
            json.loads(line)
            for line in attribution_output.read_text(encoding="utf-8").splitlines()
        ]
        assert len(attributed) == 2
        assert attributed[0]["active_injection"]["source_sha256"] == sha256_file(
            negative_wav
        )
        assert attributed[0]["active_injection"]["domain"]["family_id"] == 5
        assert attributed[0]["active_injection"]["domain"]["tokens"] == [
            "xiao3",
            "wo1",
            "xiao3",
            "ni3",
        ]
        assert attributed[1]["active_injection"] is None
        assert attributed[1]["previous_injection"]["source_sha256"] == sha256_file(
            negative_wav
        )
        assert attributed[1]["seconds_since_previous_end"] == 0.25
        attribution_summary = json.loads(
            (root / "detection-source-map.summary.json").read_text(encoding="utf-8")
        )
        assert attribution_summary["detections"] == 2
        assert attribution_summary["active_source_attributions"] == 1
        assert attribution_summary["unattributed_detections"] == 1

        bad_injections = root / "bad-injections.jsonl"
        bad_injections.write_text(
            json.dumps(
                {
                    "start_second": 1,
                    "source_path": str(negative_wav.resolve()),
                    "source_sha256": "0" * 64,
                    "source_seconds": 1.0,
                    "gain": 0.9,
                    "coverage_required": True,
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        bad_completed = annotate_far(
            domain_index=attribution_domain,
            detections=attribution_detections,
            injections=bad_injections,
            output=root / "bad-detection-source-map.jsonl",
        )
        assert bad_completed.returncode == 2

        aggregate = root / "far-aggregate.json"
        code, aggregate_summary = aggregate_far(
            outputs=stressed_outputs,
            target=aggregate,
            min_injections=6,
            min_audio_seconds=6.0,
        )
        assert code == 0
        assert aggregate_summary["schema_version"] == 1
        assert aggregate_summary["qualified"] is True
        assert aggregate_summary["false_accepts"] == 0
        assert aggregate_summary["negative_manifest_sha256"] == sha256_file(negative_manifest)
        assert aggregate_summary["hard_negative_rate_per_minute"] == 60.0
        assert aggregate_summary["hard_negative_injections"] == 6
        assert aggregate_summary["hard_negative_audio_seconds"] == 6.0
        assert aggregate_summary["min_hard_negative_injections"] == 6
        assert aggregate_summary["min_hard_negative_audio_seconds"] == 6.0

        insufficient = root / "far-insufficient.json"
        code, insufficient_summary = aggregate_far(
            outputs=stressed_outputs,
            target=insufficient,
            min_injections=7,
            min_audio_seconds=7.0,
        )
        assert code == 1
        assert insufficient_summary["qualified"] is False
        assert {
            "aggregate hard-negative injection count below minimum",
            "aggregate hard-negative audio exposure below minimum",
        }.issubset(set(insufficient_summary["violations"]))

    print("test_long_far: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
