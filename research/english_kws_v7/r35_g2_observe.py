#!/usr/bin/env python3
"""Four original observer returns for explicitly registered R35 G2 roles.

The capture/supervisor implementation is preserved from the R37 launcher;
G1 role checks are replaced by the separate G2 consumer contract. Frozen
worker bytes, runtime locks, phase watchdogs and first-return order are unchanged.
This launcher cannot admit G1, train, or reinterpret OTHER as a negative label.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
import traceback
import wave
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r35_g2 as g2


ARCHIVE_SHA256 = "0fb6807b7865ed66d2a2e966ff35eee45781b41860e66fe06e8ca298b10dbfd2"
ROLE_ROWS = {"voxcpm_targets": 8, "voxcpm_nears": 22, "voxcpm_confirmation": 32, "formal96": 96}
ROWS = 0
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
PHASE_SECONDS = {"preflight": 300, "initialize": 600, "prepare": 120,
                 "forward": 180, "materialize": 120, "seal": 120}
AUTHORITY = {"formal_study_evidence": True, "formal_gate_authority": False,
             "training_authority": False, "product_qualification": False,
             "automatic_retry": False}


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def regular(path):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)),
         "regular non-symlink file required")
    return path


def fsync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def put(path, raw):
    path = Path(path)
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(path.parent)


def write(path, value):
    put(path, (json.dumps(value, sort_keys=True, ensure_ascii=False,
                         allow_nan=False) + "\n").encode())


def read(path):
    return json.loads(regular(path).read_bytes())


def file_pin(path):
    path = regular(path)
    return {"bytes": path.stat().st_size, "sha256": sha(path)}


def arguments(args):
    return {key: str(getattr(args, key)) for key in
            ("provider", "weights", "manifest", "manifest_sha256", "output", "worker_archive",
             "role", "registration", "registration_sha256", "entry", "source_registration",
             "source_registration_sha256", "source_registration_ref", "repo", "stage", "native_journal")}


def unpack_worker(archive, output):
    need(sha(regular(archive)) == ARCHIVE_SHA256, "frozen observer archive hash")
    with zipfile.ZipFile(archive) as z:
        need(len(z.namelist()) == len(set(z.namelist())), "duplicate archive members")
        index = json.loads(z.read("SHA256SUMS.json"))
        names = sorted(name for name in index if name.startswith("worker/"))
        need(len(names) == 12, "exact frozen worker roster")
        target = output / "frozen-worker"
        target.mkdir(mode=0o700)
        pins = {}
        for name in names:
            need(name.count("/") == 1 and name.rsplit("/", 1)[1] not in ("", ".", ".."),
                 "worker member path")
            raw = z.read(name)
            actual = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            need(actual == index[name], "frozen worker file hash")
            put(target / name.split("/")[1], raw)
            pins[name.split("/")[1]] = actual
        expected = {}
        for provider in PROVIDERS:
            name = "initialization/" + provider + "/model-lock.json"
            raw = z.read(name)
            need({"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()} == index[name],
                 "original initialization lock hash")
            expected[provider] = json.loads(raw)
        write(output / "EXPECTED_INITIALIZATION_LOCKS.json", expected)
        write(output / "WORKER_FILES.json", pins)
    return target


def import_worker(output):
    worker_dir = output / "frozen-worker"
    pins = read(output / "WORKER_FILES.json")
    need({p.name for p in worker_dir.iterdir()} == set(pins), "worker directory roster")
    for name, pin in pins.items():
        need(file_pin(worker_dir / name) == pin, "worker bytes changed")
    sys.path.insert(0, str(worker_dir))
    spec = importlib.util.spec_from_file_location("formal_frozen_observe_blind", worker_dir / "observe_blind.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_manifest(path, expected_sha):
    return g2.anonymous_manifest(path, expected_sha, ROWS)


def pcm_readback(blind, row):
    wav = regular(blind / (row["id"] + ".wav"))
    need(sha(wav) == row["wav_sha256"], "original WAV hash")
    with wave.open(str(wav), "rb") as stream:
        need((stream.getframerate(), stream.getsampwidth(), stream.getnchannels(),
              stream.getnframes(), stream.getcomptype()) == (16000, 2, 1, row["samples"], "NONE"),
             "PCM16 mono 16k geometry")
        pcm = stream.readframes(stream.getnframes())
    need(len(pcm) == 2 * row["samples"] and hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"],
         "original PCM hash")
    return wav, pcm


def progress(output, phase, clip=None):
    value = {"phase": phase, "clip": clip, "monotonic_ns": time.monotonic_ns(),
             "limit_seconds": PHASE_SECONDS[phase]}
    with (output / "PROGRESS.jsonl").open("ab") as stream:
        os.chmod(stream.name, 0o600)
        stream.write((json.dumps(value, sort_keys=True) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    fsync_dir(output)


def record_process_output(output, clip, suffix, value):
    if value is not None:
        put(output / (clip + ".native-" + suffix),
            value if isinstance(value, bytes) else value.encode("utf-8"))


def preserve_native_return(output, clip, provider, value):
    """Save native values before the frozen materializer may reject any value.

    This serializer neither validates pronunciation/shape/finiteness nor changes
    the result passed to the worker. Tensors retain their original dtype and
    contiguous logical bytes, including invalid or nonfinite outputs. No pickle
    is written or loaded. Private tensor files are bound by the JSON envelope.
    """
    payloads = {}
    active = set()
    complete = True

    def typename(obj):
        return type(obj).__module__ + "." + type(obj).__qualname__

    def binary(raw):
        name = clip + ".native-return-" + str(len(payloads)).zfill(3) + ".bin"
        put(output / name, raw)
        payloads[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        return name

    def encode(obj):
        nonlocal complete
        if obj is None or type(obj) in (bool, int, str):
            return {"type": typename(obj), "value": obj}
        if type(obj) is float:
            return {"type": "builtins.float", "ieee754_le_hex": struct.pack("<d", obj).hex()}
        if type(obj) in (bytes, bytearray):
            return {"type": typename(obj), "file": binary(bytes(obj))}
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(obj, torch.Tensor):
            detached = obj.detach().cpu().contiguous()
            raw = detached.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
            return {"type": "torch.Tensor", "dtype": str(obj.dtype),
                    "shape": list(obj.shape), "device": str(obj.device),
                    "byteorder": sys.byteorder,
                    "encoding": "contiguous-logical-native-bytes", "file": binary(raw)}
        np = sys.modules.get("numpy")
        if np is not None and isinstance(obj, np.ndarray):
            return {"type": "numpy.ndarray", "dtype": obj.dtype.str,
                    "shape": list(obj.shape), "file": binary(obj.tobytes(order="C"))}
        if np is not None and isinstance(obj, np.generic):
            return {"type": typename(obj), "dtype": obj.dtype.str,
                    "file": binary(obj.tobytes())}
        ident = id(obj)
        if ident in active:
            complete = False
            return {"type": typename(obj), "cycle": True}
        active.add(ident)
        try:
            if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                return {"type": typename(obj), "fields":
                        {f.name: encode(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
            if isinstance(obj, dict):
                return {"type": typename(obj), "items": [[encode(k), encode(v)] for k, v in obj.items()]}
            if isinstance(obj, (list, tuple)):
                return {"type": typename(obj), "items": [encode(x) for x in obj]}
            if hasattr(obj, "__dict__"):
                return {"type": typename(obj), "fields": {k: encode(v) for k, v in vars(obj).items()}}
            complete = False
            return {"type": typename(obj), "unstructured_repr": repr(obj)}
        finally:
            active.remove(ident)

    native = encode(value)
    envelope = {"schema": "kws-private-native-first-return-v1", "provider": provider,
                "value": native, "payload_files": payloads, "structurally_complete": complete,
                "capture_before_materialization": True, "quality_validation_applied": False}
    path = output / (clip + ".native-return.json")
    write(path, envelope)
    return file_pin(path)


def materialize_after_preservation(output, clip, provider, result, materialize, geometry):
    """Keep the frozen materializer untouched and callable exactly once."""
    preserve_native_return(output, clip, provider, result)
    return materialize(result, geometry) if provider == "phoneme" else materialize(result)


def stop_process_group(process):
    """Stop every native descendant even when its leader has already exited."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=3)


@contextlib.contextmanager
def parakeet_capture(output, clip):
    """Preserve native pipes; return the unchanged original subprocess result."""
    original = subprocess.run
    calls = 0

    def capture(*args, **kwargs):
        nonlocal calls
        calls += 1
        need(calls == 1, "one Parakeet subprocess per frozen forward")
        write(output / (clip + ".native-process-started.json"),
              {"command": [str(x) for x in args[0]], "attempts": 1,
               "timeout_seconds": kwargs.get("timeout"), **AUTHORITY})
        try:
            result = original(*args, **kwargs)
        except subprocess.TimeoutExpired as exc:
            record_process_output(output, clip, "stdout", exc.stdout)
            record_process_output(output, clip, "stderr", exc.stderr)
            write(output / (clip + ".native-process-failed.json"),
                  {"exception_type": type(exc).__name__, "timeout_seconds": exc.timeout})
            raise
        record_process_output(output, clip, "stdout", result.stdout)
        record_process_output(output, clip, "stderr", result.stderr)
        write(output / (clip + ".native-process-returned.json"),
              {"returncode": result.returncode, "attempts": 1})
        return result

    subprocess.run = capture
    try:
        yield
    finally:
        subprocess.run = original


def child(args):
    out = args.output
    need(read(out / "STARTED.json")["arguments"] == arguments(args), "parent command binding")
    write(out / "CHILD_STARTED.json", {"pid": os.getpid(), "attempts": 1, **AUTHORITY})
    entered = returned = captures = 0
    clip = None
    phase = "preflight"
    try:
        progress(out, phase)
        frozen = import_worker(out)
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ[key] = "1"
        frozen.deny_network()
        rows = validate_manifest(args.manifest, args.manifest_sha256)
        verified = frozen.verify(args.provider, args.weights, args.manifest, expected_rows=ROWS)
        need(verified == rows, "original worker verified the same complete role rows")
        model_pins = read(out / "frozen-worker/pins.json")[args.provider]
        actual_pins = {name: file_pin(args.weights / name) for name in model_pins}
        need(all(all(actual_pins[name][k] == v for k, v in pin.items())
                 for name, pin in model_pins.items()), "actual asset byte readback")
        write(out / "preflight.json", {"provider": args.provider, "manifest": args.manifest_sha256,
              "rows": ROWS, "network_connect_denied": True, "assets": actual_pins,
              "runtime_lock": sha(out / ("frozen-worker/" + args.provider + ".lock")),
              "identity": read(out / "frozen-worker/identities.json")[args.provider],
              "worker_files": read(out / "WORKER_FILES.json"), **AUTHORITY})
        phase = "initialize"
        progress(out, phase)
        write(out / "MODEL_INITIALIZATION_STARTED.json", {"provider": args.provider, "attempts": 1, **AUTHORITY})
        if args.provider == "phoneme":
            from native_phone import _load_native
            prepare, forward, materialize, lock = _load_native(args.provider, args.weights, out)
        else:
            from native_text import _load_text
            (prepare, forward, materialize), lock = _load_text(args.provider, args.weights)
        write(out / "model-lock.json", lock)
        need(lock == read(out / "EXPECTED_INITIALIZATION_LOCKS.json")[args.provider],
             "exact original native initialization lock")
        write(out / "MODEL_INITIALIZATION_RETURNED.json", {"provider": args.provider,
              "native_forwards": 0, "model_lock_sha256": sha(out / "model-lock.json"), **AUTHORITY})
        for row in rows:
            clip = row["id"]
            phase = "prepare"
            progress(out, phase, clip)
            wav, pcm = pcm_readback(args.manifest.parent, row)
            geometry = {"pcm_samples": row["samples"], "full_to_crop_offset_16k": 0}
            write(out / (clip + ".prepare-started.json"), {"input": row["pcm_sha256"], "attempts": 1})
            if args.provider == "phoneme":
                batch, facts, norm, mask = prepare(pcm, geometry)
                put(out / (clip + ".normalized.f32"), norm)
                put(out / (clip + ".mask.i32"), mask)
                write(out / (clip + ".preparation.json"), facts)
            else:
                batch = prepare(pcm, wav, geometry)
            phase = "forward"
            progress(out, phase, clip)
            need(entered < ROWS, "bounded registered-role native forwards")
            write(out / (clip + ".started.json"), {"input": row["pcm_sha256"], "attempts": 1,
                  "manifest_sha256": args.manifest_sha256, "sequence": entered + 1,
                  "maximum_native_forwards": ROWS, **AUTHORITY})
            entered += 1
            with parakeet_capture(out, clip) if args.provider == "parakeet" else contextlib.nullcontext():
                result = forward(batch)
            returned += 1
            write(out / (clip + ".returned.json"), {"input": row["pcm_sha256"], "native_return": True})
            phase = "materialize"
            progress(out, phase, clip)
            if args.provider == "phoneme":
                values, logits = materialize_after_preservation(out, clip, args.provider,
                                                               result, materialize, geometry)
                put(out / (clip + ".f32"), logits)
                write(out / (clip + ".logits-metadata.json"), values)
                value = {"normalized_input_sha256": hashlib.sha256(norm).hexdigest(),
                         "mask_sha256": hashlib.sha256(mask).hexdigest(),
                         "logits_sha256": hashlib.sha256(logits).hexdigest(),
                         "tokens": values["phone_tokens"], "frame_ids": values["frame_ids"]}
            else:
                value = {"transcript": materialize_after_preservation(out, clip, args.provider,
                                                                      result, materialize, geometry)}
            write(out / (clip + ".capture.json"), {"input": row["pcm_sha256"], **value})
            captures += 1
            del batch, result
        phase = "seal"
        progress(out, phase)
        need(validate_manifest(args.manifest, args.manifest_sha256) == rows, "unchanged original batch")
        need(entered == returned == captures == ROWS, "complete registered-role first returns")
        write(out / "sealed.json", {"rows": [{"id": r["id"], "input": r["pcm_sha256"],
              "capture": sha(out / (r["id"] + ".capture.json")),
              "native_return": sha(out / (r["id"] + ".native-return.json"))} for r in rows]})
        write(out / "CHILD_COMPLETED.json", {"provider": args.provider,
              "manifest_sha256": args.manifest_sha256, "attempted_forwards": entered,
              "returned_forwards": returned, "captures": captures,
              "sealed_sha256": sha(out / "sealed.json"), **AUTHORITY})
        return 0
    except BaseException as exc:
        stopped = {"provider": args.provider, "phase": phase, "clip": clip,
              "exception_type": type(exc).__name__, "reason": str(exc),
              "attempted_forwards": entered, "returned_forwards": returned, "captures": captures,
              **AUTHORITY}
        write(out / "CHILD_FAILED.json", stopped)
        if clip is not None:
            write(out / (clip + ".failed.json"), stopped)
        traceback.print_exc()
        return 2


def supervisor(args):
    need(not os.path.lexists(args.output), "new output required; existing attempt cannot resume")
    need(args.output.parent.is_dir() and not any(p.is_symlink() for p in (args.output, *args.output.parents)),
         "existing regular output parent")
    args.output.mkdir(mode=0o700)
    fsync_dir(args.output.parent)
    out = args.output
    process = None
    failure = None
    write(out / "STARTED.json", {"arguments": arguments(args), "argv": sys.argv,
          "launcher": file_pin(Path(__file__)), "python": {"executable": sys.executable,
          "version": sys.version, "binary": file_pin(Path(sys.executable).resolve())},
          "worker_archive": file_pin(args.worker_archive), "phase_limits_seconds": PHASE_SECONDS,
          "total_native_forwards_max": ROWS, "parakeet_private_pipe_tap": True, **AUTHORITY})
    try:
        unpack_worker(args.worker_archive, out)
        command = [sys.executable, "-I", "-B", str(Path(__file__).absolute()), "--_execute-child"]
        for name, value in arguments(args).items():
            command += ["--" + name.replace("_", "-"), value]
        for gate in args.prior_gate:
            command += ["--prior-gate", str(gate)]
        write(out / "CHILD_COMMAND.json", {"argv": command})
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        with (out / "private.stdout.log").open("xb") as stdout, (out / "private.stderr.log").open("xb") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
            began = time.monotonic_ns()
            while process.poll() is None:
                current = {"phase": "preflight", "monotonic_ns": began,
                           "limit_seconds": PHASE_SECONDS["preflight"]}
                journal = out / "PROGRESS.jsonl"
                if journal.exists():
                    complete = journal.read_bytes().split(b"\n")[:-1]
                    if complete:
                        current = json.loads(complete[-1])
                need(current["limit_seconds"] == PHASE_SECONDS[current["phase"]], "fixed phase time limit")
                if (time.monotonic_ns() - current["monotonic_ns"]) / 1e9 > current["limit_seconds"]:
                    raise TimeoutError("private observer phase timeout: " + current["phase"])
                time.sleep(0.2)
            stdout.flush(); os.fsync(stdout.fileno())
            stderr.flush(); os.fsync(stderr.fileno())
        need(process.returncode == 0 and (out / "CHILD_COMPLETED.json").is_file(), "private observer child failed")
        done = read(out / "CHILD_COMPLETED.json")
        need(done["manifest_sha256"] == args.manifest_sha256 and done["provider"] == args.provider
             and done["attempted_forwards"] == done["returned_forwards"] == done["captures"] == ROWS,
             "bounded original result readback")
        write(out / "COMPLETED.json", {**done, "exit_code": process.returncode,
              "private_stdout": file_pin(out / "private.stdout.log"),
              "private_stderr": file_pin(out / "private.stderr.log")})
    except BaseException as exc:
        failure = exc
        stop_process_group(process)
        logs = {}
        for name in ("private.stdout.log", "private.stderr.log"):
            if (out / name).is_file():
                with (out / name).open("rb") as stream:
                    os.fsync(stream.fileno())
                logs[name] = file_pin(out / name)
        write(out / "FAILED.json", {"provider": args.provider, "exception_type": type(exc).__name__,
              "reason": str(exc), "child_exit_code": None if process is None else process.returncode,
              "started_records": len(list(out.glob("*.started.json"))),
              "returned_records": len(list(out.glob("*.returned.json"))),
              "capture_records": len(list(out.glob("*.capture.json"))), "private_logs": logs, **AUTHORITY})
    print(json.dumps({"status": "FAILED" if failure else "REGISTERED_ROLE_OBSERVATIONS_COMPLETE",
          "provider": args.provider, "rows_planned": ROWS, "private_records": str(out), **AUTHORITY}, sort_keys=True))
    return 2 if failure else 0


def main():
    global ROWS, AUTHORITY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=PROVIDERS, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-archive", type=Path, required=True)
    parser.add_argument("--role", choices=tuple(ROLE_ROWS), required=True)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--registration-sha256")
    g2.add_arguments(parser)
    parser.add_argument("--_execute-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    ROWS = ROLE_ROWS[args.role]
    args.registration = args.source_registration
    args.registration_sha256 = args.source_registration_sha256
    registration, _, _, _ = g2.execution_context(args)
    need(args.output.resolve() == (args.stage / "observations" / args.provider).resolve(),
         "R35_G2_FIXED_OBSERVER_OUTPUT")
    if not args._execute_child:
        need(not os.path.lexists(args.output), "new original observer output")
        g2.claim_attempt(args, "observer-" + args.provider, registration)
    need(re.fullmatch("[a-f0-9]{64}", args.registration_sha256), "fixed study registration digest")
    args.registration = args.registration.absolute()
    need(sha(regular(args.registration)) == args.registration_sha256, "registered source study bytes")
    AUTHORITY = {**AUTHORITY, "study_role": args.role,
                 "study_registration_sha256": args.registration_sha256}
    need(re.fullmatch("[a-f0-9]{64}", args.manifest_sha256), "exact anonymous manifest hash argument")
    for name in ("weights", "manifest", "output", "worker_archive"):
        setattr(args, name, getattr(args, name).absolute())
    os.umask(0o077)
    def stopped(signum, frame):
        raise InterruptedError("observer process received signal " + str(signum))
    signal.signal(signal.SIGTERM, stopped)
    return child(args) if args._execute_child else supervisor(args)


if __name__ == "__main__":
    raise SystemExit(main())
