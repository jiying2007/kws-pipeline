"""Collect four real, unprompted E1 observers with immutable first-attempt records.

prepare/preflight/index never construct a neural model. Only explicit run starts
sequential provider workers. Every row is claimed before preprocessing and each
native invocation has separate started/returned markers. Missing, failed and
timed-out returns stay missing evidence; this collector never assigns labels.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import PROVIDERS, canonical, digest, is_digest, member, need, object_hash, read_json

MODELS = {
    "qwen": {"model_id": "Qwen/Qwen3-ASR-0.6B", "revision": "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"},
    "whisper": {"model_id": "openai/whisper-small", "revision": "31243bad24cc746f07d4c8bfdd2d974872cb1803"},
    "parakeet": {"model_id": "nvidia/parakeet-tdt-0.6b-v3", "revision": "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"},
    "phoneme": {"model_id": "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "revision": "2c733782da5604684829819a5eb744c193fe9398"},
}
DECODE = {
    "qwen": {"language": "English", "context": "", "max_new_tokens": 128, "batch_size": 1,
             "dtype": "float32", "device": "cpu", "attention": "sdpa", "return_time_stamps": False},
    "whisper": {"language": "en", "task": "transcribe", "fp16": False, "prompt": None,
                "prefix": None, "temperature": 0.0, "without_timestamps": True, "beam_size": None,
                "best_of": None, "window_samples": 480000, "padding": "waveform_right_zero_only"},
    "parakeet": {"device": "cpu", "warmup": False, "prompt": None, "streaming": False},
    "phoneme": {"device": "cpu", "dtype": "float32", "attention_mask_dtype": "int32",
                "whole_pcm": True, "weights_only": True, "strict_state_dict": True},
}


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def helper_pins():
    return {name: file_sha(HERE / name) for name in ("common.py", "source_evidence.py")}


def put(path, raw):
    with Path(path).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def write_once(path, value):
    put(path, canonical(value) + b"\n")


def relative(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    need(path.is_relative_to(root), "OUTPUT_OUTSIDE_STUDY_ROOT")
    return path.relative_to(root).as_posix()


def asset_check(asset):
    need(set(asset) == {"path", "sha256", "bytes"} and Path(asset["path"]).is_absolute()
         and is_digest(asset["sha256"]) and type(asset["bytes"]) is int and asset["bytes"] >= 0,
         "EXACT_ASSET_PIN")
    path = Path(asset["path"])
    # A venv interpreter alias must retain its original path; the resolved bytes
    # are hashed. Provider model assets themselves are regular local files.
    need(path.is_file() and path.stat().st_size == asset["bytes"]
         and file_sha(path) == asset["sha256"], "ASSET_CHANGED:" + str(path))


def validate_lock(lock, verify=False, provider=None):
    need(lock.get("schema") == "kws-e1-observer-asset-lock-v1" and
         set(lock.get("providers", {})) == set(PROVIDERS), "FOUR_OBSERVER_ASSET_LOCK")
    checked = set()
    for name in ([provider] if provider else PROVIDERS):
        item = lock["providers"][name]
        need(item.get("model") == MODELS[name] and item.get("model_identity_sha256") == object_hash(MODELS[name]),
             "FIXED_OBSERVER_MODEL_IDENTITY")
        need(item.get("decode_config") == DECODE[name], "FIXED_UNPROMPTED_DECODE")
        need(type(item.get("threads")) is int and 1 <= item["threads"] <= 8, "THREAD_BUDGET")
        assets = item.get("assets")
        need(isinstance(assets, list) and assets, "ASSET_INVENTORY_REQUIRED")
        paths = {a["path"] for a in assets}
        need(len(paths) == len(assets) and item.get("python") in paths, "PINNED_INTERPRETER_AND_UNIQUE_ASSETS")
        required = ([item.get("binary"), item.get("model_path")] if name == "parakeet" else
                    [item.get("model_path")] if name == "whisper" else
                    [str(Path(item.get("model_dir", "")) / filename) for filename in
                     (("model.safetensors", "config.json") if name == "qwen" else
                      ("pytorch_model.bin", "config.json", "preprocessor_config.json", "vocab.json"))])
        need(all(path in paths for path in required), "PINNED_MODEL_ENTRYPOINT")
        need(all(a["bytes"] > 0 for a in assets if a["path"] in set(required) | {item["python"]}),
             "NONEMPTY_MODEL_AND_INTERPRETER")
        need(isinstance(item.get("packages"), dict) and item["packages"], "ACTUAL_RUNTIME_VERSIONS_REQUIRED")
        if verify:
            for asset in assets:
                key = (asset["path"], asset["sha256"], asset["bytes"])
                if key not in checked:
                    asset_check(asset)
                    checked.add(key)
    return lock


def validate_plan(plan):
    need(plan.get("schema") == "kws-e1-observation-plan-v1" and plan.get("collector_sha256") == file_sha(__file__),
         "FROZEN_COLLECTOR_PLAN")
    need(plan.get("helper_sha256") == helper_pins(), "FROZEN_COLLECTOR_HELPERS")
    need(plan.get("stage") in ("E1-A", "E1-B") and
         len(plan.get("planned_rows", [])) == (84 if plan["stage"] == "E1-A" else 288), "FIXED_E1_DENOMINATOR")
    need(len(set(plan["planned_rows"])) == len(plan["planned_rows"]) and
         all(re.fullmatch(r"[0-9a-f]{32}", row) for row in plan["planned_rows"]), "OPAQUE_UNIQUE_ROW_IDS")
    need(is_digest(plan.get("generation_plan_sha256")) and is_digest(plan.get("evidence_rule_sha256")), "SOURCE_PLAN_BINDING")
    rows = plan.get("rows", [])
    need(rows and len({r["row_id"] for r in rows}) == len(rows)
         and {r["row_id"] for r in rows} <= set(plan["planned_rows"]), "ELIGIBLE_SOURCE_ROWS_REQUIRED")
    for row in rows:
        need(set(row) == {"row_id", "wav_path", "wav_sha256", "pcm_sha256", "samples"}
             and is_digest(row["wav_sha256"]) and is_digest(row["pcm_sha256"])
             and type(row["samples"]) is int and 6400 <= row["samples"] <= 16 * 16000, "UNLABELLED_PCM_ROSTER")
    budget = plan.get("budget", {})
    need(set(budget) == {"max_calls", "per_call_seconds", "initialization_seconds", "total_seconds"}
         and budget["max_calls"] == 4 * len(rows)
         and all(type(v) is int and v > 0 for v in budget.values()), "FIXED_CALL_TIME_BUDGET")
    need(plan.get("automatic_retries") == 0 and plan.get("target_prompt_supplied") is False,
         "NO_RETRY_NO_TARGET_PROMPT")
    validate_lock(plan["asset_lock"])
    need(plan.get("asset_lock_sha256") == object_hash(plan["asset_lock"]), "ASSET_LOCK_BINDING")
    return plan


def pcm_bytes(raw):
    # The same raw-PCM contract as source_evidence, with no numerical imports.
    with wave.open(io.BytesIO(raw), "rb") as handle:
        need(handle.getnchannels() == 1 and handle.getsampwidth() == 2 and
             handle.getframerate() == 16000 and handle.getcomptype() == "NONE", "PCM16_MONO_16K")
        count = handle.getnframes()
        need(6400 <= count <= 16 * 16000, "SOURCE_DURATION_RANGE")
        pcm = handle.readframes(count)
    need(len(pcm) == count * 2, "COMPLETE_PCM")
    return pcm


def prepare(root, generation_plan, generation_dir, lock_path, rules_path, output,
            per_call_seconds=180, initialization_seconds=300, total_seconds=14400):
    sys.path.insert(0, str(HERE.parent / "paired_source"))
    import e1_experiment as e1
    root = Path(root).resolve()
    generation_plan, generation_dir = Path(generation_plan), Path(generation_dir)
    source = read_json(generation_plan)
    e1.validate_plan(source)
    source_sha = file_sha(generation_plan)
    lock, rules = read_json(lock_path), read_json(rules_path)
    validate_lock(lock, verify=True)
    need(source["evidence_rule_sha256"] == object_hash(rules), "RULE_NOT_FROZEN_BEFORE_GENERATION")
    need(rules["observer_model_identity_sha256"] == {p: object_hash(MODELS[p]) for p in PROVIDERS}, "RULE_OBSERVERS_CHANGED")
    vocab = next(a for a in lock["providers"]["phoneme"]["assets"] if a["path"].endswith("/vocab.json"))
    need(vocab["sha256"] == rules["vocab_sha256"], "RULE_VOCAB_CHANGED")
    rows, unavailable = [], []
    for planned in source["rows"]:
        row_id = planned["row_id"]
        try:
            receipt = e1.verify_receipt(source, source_sha, generation_dir, row_id)
            wav = generation_dir / "attempts" / row_id / "observed.wav"
            raw = member(root, relative(root, wav), receipt["observer_wav_sha256"], 1024 ** 2)
            pcm = pcm_bytes(raw)
            need(digest(pcm) == receipt["observer_pcm_sha256"], "SOURCE_PCM_CHANGED")
            rows.append(dict(row_id=row_id, wav_path=relative(root, wav), wav_sha256=digest(raw),
                             pcm_sha256=digest(pcm), samples=len(pcm) // 2))
        except (OSError, ValueError, KeyError, TypeError, wave.Error) as exc:
            unavailable.append({"row_id": row_id, "reason": type(exc).__name__ + ":" + str(exc)})
    result = dict(schema="kws-e1-observation-plan-v1", stage=source["stage"],
                  generation_plan_sha256=source_sha, evidence_rule_sha256=source["evidence_rule_sha256"],
                  collector_sha256=file_sha(__file__), asset_lock=lock, asset_lock_sha256=object_hash(lock),
                  helper_sha256=helper_pins(),
                  planned_rows=[r["row_id"] for r in source["rows"]], rows=rows, unavailable_rows=unavailable,
                  automatic_retries=0, target_prompt_supplied=False, promotion_allowed=False,
                  budget=dict(max_calls=4 * len(rows), per_call_seconds=per_call_seconds,
                              initialization_seconds=initialization_seconds, total_seconds=total_seconds))
    validate_plan(result)
    write_once(output, result)
    return {"plan_sha256": file_sha(output), "registered_rows": len(source["rows"]), "eligible_rows": len(rows),
            "unavailable_rows": len(unavailable), "native_inference_calls": 0, "model_initializations": 0}


def preflight(root, plan):
    validate_plan(plan)
    validate_lock(plan["asset_lock"], verify=True)
    for row in plan["rows"]:
        pcm = pcm_bytes(member(root, row["wav_path"], row["wav_sha256"], 1024 ** 2))
        need(digest(pcm) == row["pcm_sha256"] and len(pcm) == row["samples"] * 2, "UNCHANGED_COMPLETE_PCM")
    return {"ready": True, "native_inference_calls": 0, "model_initializations": 0,
            "eligible_rows": len(plan["rows"]), "maximum_calls": plan["budget"]["max_calls"]}


def runtime_versions(item):
    versions = {package: importlib.metadata.version(package) for package in item["packages"]}
    need(versions == item["packages"], "RUNTIME_VERSION_DRIFT")
    return versions


def load_backend(provider, item):
    """Load one fixed local backend without any inference or hidden warmup."""
    if provider == "parakeet":
        def prepare_input(pcm, wav, folder):
            return wav, {"input_scope": "entire_uncropped_wav", "samples": len(pcm) // 2}

        def forward(value):
            env = dict(os.environ, LD_LIBRARY_PATH=":".join(item.get("library_paths", [])),
                       NEMO_SPEECH_MODEL_DIR=str(Path(item["model_path"]).parent))
            command = [item["binary"], "transcribe", str(value), "--model", item["model_path"],
                       "--device", "cpu", "--no-warmup"]
            return command, subprocess.run(command, cwd=str(value.parent), env=env,
                                           capture_output=True, check=False)

        def capture(value, folder):
            command, result = value
            raw = dict(argv=command, returncode=result.returncode,
                       stdout_base64=base64.b64encode(result.stdout).decode("ascii"),
                       stderr_base64=base64.b64encode(result.stderr).decode("ascii"))
            put(folder / "native_return.json", canonical(raw) + b"\n")
            need(result.returncode == 0, "PARAKEET_NONZERO_NATIVE_RETURN")
            return {}
        return prepare_input, forward, capture

    import numpy as np
    import torch
    torch.set_num_threads(item["threads"])
    if provider == "qwen":
        from qwen_asr import Qwen3ASRModel
        from qwen_asr.inference.utils import MAX_ASR_INPUT_SECONDS
        need(MAX_ASR_INPUT_SECONDS >= 30, "QWEN_SINGLE_SHORT_CHUNK")
        model = Qwen3ASRModel.from_pretrained(item["model_dir"], dtype=torch.float32, device_map="cpu",
                    max_inference_batch_size=1, max_new_tokens=128, attn_implementation="sdpa", local_files_only=True)

        def prepare_input(pcm, wav, folder):
            values = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            return (values, 16000), {"input_scope": "entire_uncropped_pcm", "samples": len(values)}

        def forward(value):
            return model.transcribe(audio=value, language="English", context="", return_time_stamps=False)

        def capture(value, folder):
            need(type(value) is list and len(value) == 1 and type(value[0].text) is str, "QWEN_NATIVE_SHAPE")
            need(dataclasses.is_dataclass(value[0]), "QWEN_NATIVE_DATACLASS")
            put(folder / "native_return.json", canonical([dataclasses.asdict(value[0])]) + b"\n")
            return {}
        return prepare_input, forward, capture

    if provider == "whisper":
        import whisper
        model = whisper.load_model(item["model_path"], device="cpu")
        options = whisper.DecodingOptions(language="en", task="transcribe", fp16=False, prompt=None, prefix=None,
                                         temperature=0.0, without_timestamps=True, beam_size=None, best_of=None)

        def prepare_input(pcm, wav, folder):
            values = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            need(0 < len(values) <= whisper.audio.N_SAMPLES, "WHISPER_NO_TRIMMING")
            padded = whisper.pad_or_trim(values, whisper.audio.N_SAMPLES)
            mel = whisper.log_mel_spectrogram(padded, n_mels=model.dims.n_mels)
            return mel, {"input_scope": "entire_pcm_right_zero_padded", "samples": len(values),
                         "padded_samples": len(padded), "mel_shape": list(mel.shape)}

        def forward(value):
            return model.decode(value, options)

        def capture(value, folder):
            # Retain native decode fields, excluding the large internal audio
            # feature tensor. No post-hoc text correction is applied.
            fields = ("language", "language_probs", "tokens", "text", "avg_logprob", "no_speech_prob",
                      "temperature", "compression_ratio")
            need(type(value.text) is str, "WHISPER_NATIVE_SHAPE")
            put(folder / "native_return.json", canonical({key: getattr(value, key) for key in fields}) + b"\n")
            return {}
        return prepare_input, forward, capture

    need(provider == "phoneme", "FIXED_NATIVE_PROVIDER")
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
    folder = Path(item["model_dir"])
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(folder), local_files_only=True)
    need(extractor.sampling_rate == 16000 and extractor.do_normalize is True and
         extractor.return_attention_mask is True, "NATIVE_PHONEME_EXTRACTOR")
    model = Wav2Vec2ForCTC(Wav2Vec2Config.from_json_file(str(folder / "config.json")))
    state = torch.load(str(folder / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    need(isinstance(state, dict) and all(type(k) is str and isinstance(v, torch.Tensor) for k, v in state.items()),
         "TENSOR_ONLY_STATE_DICT")
    model.load_state_dict(state, strict=True)
    del state
    model.to(device="cpu", dtype=torch.float32).eval()

    def prepare_input(pcm, wav, folder):
        values = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        batch = extractor(values, sampling_rate=16000, return_tensors="pt", padding=False,
                          return_attention_mask=True)
        batch["attention_mask"] = batch["attention_mask"].to(dtype=torch.int32)
        need(tuple(batch["input_values"].shape) == (1, len(values)) and
             tuple(batch["attention_mask"].shape) == (1, len(values)) and
             int(batch["attention_mask"].sum()) == len(values), "COMPLETE_NATIVE_FEATURE_INPUT")
        put(folder / "normalized-input.f32", batch["input_values"].numpy().astype("<f4", copy=False).tobytes())
        put(folder / "attention-mask.i32", batch["attention_mask"].numpy().astype("<i4", copy=False).tobytes())
        return batch, {"input_scope": "entire_normalized_pcm", "samples": len(values),
                       "normalized_input_sha256": file_sha(folder / "normalized-input.f32"),
                       "attention_mask_sha256": file_sha(folder / "attention-mask.i32")}

    def forward(value):
        with torch.inference_mode():
            return model(**value).logits

    def capture(value, folder):
        logits = value.detach().to(device="cpu", dtype=torch.float32).numpy()
        need(logits.ndim == 3 and logits.shape[0] == 1 and logits.shape[2] == 392 and
             np.isfinite(logits).all(), "NATIVE_FINITE_PHONEME_LOGITS")
        logits = logits[0].astype("<f4", copy=False)
        put(folder / "logits.f32", logits.tobytes(order="C"))
        put(folder / "native_return.json", canonical({"shape": list(logits.shape), "dtype": "float32-little-endian",
                    "frame_ids": logits.argmax(axis=1).tolist(), "logits_sha256": file_sha(folder / "logits.f32")}) + b"\n")
        return {"logits_shape": list(logits.shape), "logits_sha256": file_sha(folder / "logits.f32")}
    return prepare_input, forward, capture


def claim_path(root, plan, provider, row_id):
    return Path(root) / "observer-claims" / plan["generation_plan_sha256"] / provider / (row_id + ".json")


def execute_rows(root, plan, plan_sha, provider, output, backend):
    """Model-free test seam; the public worker always constructs load_backend."""
    item = plan["asset_lock"]["providers"][provider]
    prepare_input, forward, capture = backend
    for row in plan["rows"]:
        folder = output / "rows" / row["row_id"]
        folder.mkdir(parents=True, exist_ok=False)
        claim = claim_path(root, plan, provider, row["row_id"])
        claim.parent.mkdir(parents=True, exist_ok=True)
        base = dict(provider=provider, row_id=row["row_id"], pcm_sha256=row["pcm_sha256"],
                    model_identity_sha256=item["model_identity_sha256"], plan_sha256=plan_sha,
                    collector_sha256=plan["collector_sha256"],
                    asset_lock_sha256=plan["asset_lock_sha256"], target_prompt_supplied=False, attempt=1,
                    automatic_retries=0, decode_config=DECODE[provider])
        started = returned = False
        try:
            write_once(claim, dict(base, output=relative(root, folder)))
            raw = member(root, row["wav_path"], row["wav_sha256"], 1024 ** 2)
            pcm = pcm_bytes(raw)
            need(digest(pcm) == row["pcm_sha256"] and len(pcm) == row["samples"] * 2, "UNCHANGED_SOURCE_PCM")
            put(folder / "input.wav", raw)
            (folder / "input.wav").chmod(0o400)
            value, facts = prepare_input(pcm, folder / "input.wav", folder)
            request = dict(base, schema="kws-e1-observer-request-v1", source_wav_sha256=row["wav_sha256"],
                           samples=row["samples"], input=facts, input_wav_path=relative(root, folder / "input.wav"))
            write_once(folder / "request.json", request)
            write_once(folder / "NATIVE_STARTED.json", dict(base, monotonic_seconds=time.monotonic(), native_attempts=1))
            started = True
            native = forward(value)
            returned = True
            write_once(folder / "NATIVE_RETURNED.json", dict(base, monotonic_seconds=time.monotonic(), native_returns=1))
            details = capture(native, folder)
            need(file_sha(folder / "input.wav") == row["wav_sha256"], "NATIVE_INPUT_MUTATED")
            result = dict(base, schema="kws-e1-observer-return-v1", status="returned", native_attempts=1, native_returns=1,
                          request_path=relative(root, folder / "request.json"), request_sha256=file_sha(folder / "request.json"),
                          native_return_path=relative(root, folder / "native_return.json"),
                          native_return_sha256=file_sha(folder / "native_return.json"), **details)
            if provider == "phoneme":
                result.update(logits_path=relative(root, folder / "logits.f32"),
                              vocab_path=relative(root, output / "vocab.json"), vocab_sha256=file_sha(output / "vocab.json"))
            write_once(folder / "returned.json", result)
        except Exception as exc:
            write_once(folder / "failed.json", dict(base, status="failed_no_retry", native_attempts=int(started),
                       native_returns=int(returned), failure=type(exc).__name__ + ":" + str(exc)))


def worker(root, plan_path, expected_sha, provider, output):
    need(file_sha(plan_path) == expected_sha, "PLAN_BYTES_CHANGED")
    plan = validate_plan(read_json(plan_path))
    item = plan["asset_lock"]["providers"][provider]
    validate_lock(plan["asset_lock"], verify=True, provider=provider)
    versions = runtime_versions(item)
    write_once(output / "MODEL_LOAD_STARTED.json", {"monotonic_seconds": time.monotonic(), "native_inference_calls": 0,
               "python_model_initialization_attempts": 0 if provider == "parakeet" else 1})
    backend = load_backend(provider, item)
    write_once(output / "MODEL_READY.json", {"provider": provider, "runtime_versions": versions,
               "asset_lock_sha256": plan["asset_lock_sha256"], "native_inference_calls": 0,
               "python_models_loaded": 0 if provider == "parakeet" else 1,
               "initialization": "native_process_loads_inside_call" if provider == "parakeet" else "model_loaded_without_warmup"})
    if provider == "phoneme":
        put(output / "vocab.json", Path(item["model_dir"], "vocab.json").read_bytes())
    execute_rows(root, plan, expected_sha, provider, output, backend)
    write_once(output / "WORKER_DONE.json", {"provider": provider, "finished": True})


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # The leader may exit before a native grandchild does. Always terminate the
    # remaining group, including descendants which ignored SIGTERM.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)


def run(root, plan_path, expected_sha, output):
    root, output, plan_path = Path(root).resolve(), Path(output).resolve(), Path(plan_path).resolve()
    need(file_sha(plan_path) == expected_sha, "EXPLICIT_FROZEN_PLAN_SHA_REQUIRED")
    plan = validate_plan(read_json(plan_path))
    preflight(root, plan)
    relative(root, output)
    output.mkdir(parents=True, exist_ok=False)
    write_once(output / "STARTED.json", {"plan_sha256": expected_sha, "collector_sha256": file_sha(__file__),
                                         "maximum_native_calls": plan["budget"]["max_calls"]})
    deadline = time.monotonic() + plan["budget"]["total_seconds"]
    for provider in PROVIDERS:
        if time.monotonic() >= deadline:
            break
        item = plan["asset_lock"]["providers"][provider]
        directory = output / provider
        directory.mkdir()
        command = [item["python"], "-B", str(Path(__file__).resolve()), "_worker", "--root", str(root),
                   "--plan", str(plan_path), "--expected-plan-sha256", expected_sha,
                   "--provider", provider, "--output", str(directory)]
        env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS=str(item["threads"]),
                   MKL_NUM_THREADS=str(item["threads"]), PYTHONHASHSEED="0")
        write_once(directory / "PROCESS_STARTED.json", {"argv": command, "monotonic_seconds": time.monotonic()})
        reason = None
        begun = time.monotonic()
        with (directory / "worker.log").open("xb") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    now = time.monotonic()
                    if now >= deadline:
                        reason = "total_time_budget"
                    elif not (directory / "MODEL_READY.json").exists() and now - begun > plan["budget"]["initialization_seconds"]:
                        reason = "initialization_time_budget"
                    else:
                        for started in (directory / "rows").glob("*/NATIVE_STARTED.json"):
                            if (started.parent / "NATIVE_RETURNED.json").exists() or (started.parent / "failed.json").exists():
                                continue
                            try:
                                when = read_json(started)["monotonic_seconds"]
                            except (ValueError, OSError):
                                continue
                            if now - when > plan["budget"]["per_call_seconds"]:
                                reason = "native_call_time_budget"
                                break
                    if reason:
                        stop_process(process)
                        break
                    time.sleep(.2)
            finally:
                if process.poll() is None:
                    stop_process(process)
        write_once(directory / "PROCESS_TERMINAL.json", {"returncode": process.returncode, "termination_reason": reason,
                                                        "automatic_retries": 0, "elapsed_seconds": time.monotonic() - begun})
    result = index(root, plan, output)
    write_once(output / "INDEX.json", result)
    return {key: result[key] for key in ("registered_rows", "eligible_rows", "provider_process_attempts",
            "python_model_initialization_attempts", "python_models_loaded", "parakeet_native_load_attempts",
            "native_attempts", "native_returns", "captured_returns")}


def index(root, plan, output):
    validate_plan(plan)
    rows, started_count, return_count, captured = {}, 0, 0, 0
    processes = initializations = loaded = parakeet_loads = 0
    for provider in PROVIDERS:
        directory = Path(output) / provider
        processes += int((directory / "PROCESS_STARTED.json").is_file())
        if (directory / "MODEL_LOAD_STARTED.json").is_file():
            initializations += read_json(directory / "MODEL_LOAD_STARTED.json")["python_model_initialization_attempts"]
        if (directory / "MODEL_READY.json").is_file():
            loaded += read_json(directory / "MODEL_READY.json")["python_models_loaded"]
    for row in plan["rows"]:
        observations = {}
        for provider in PROVIDERS:
            folder = Path(output) / provider / "rows" / row["row_id"]
            started_count += int((folder / "NATIVE_STARTED.json").is_file())
            if provider == "parakeet":
                parakeet_loads += int((folder / "NATIVE_STARTED.json").is_file())
            return_count += int((folder / "NATIVE_RETURNED.json").is_file())
            path = folder / "returned.json"
            if path.is_file():
                value = read_json(path)
                need(value["provider"] == provider and value["pcm_sha256"] == row["pcm_sha256"]
                     and value["status"] == "returned", "CAPTURE_IDENTITY")
                observations[provider] = {"path": relative(root, path), "sha256": file_sha(path)}
                captured += 1
        rows[row["row_id"]] = observations
    need(captured <= return_count <= started_count <= plan["budget"]["max_calls"], "NATIVE_COUNTS_INCONSISTENT")
    return dict(schema="kws-e1-observation-index-v1", generation_plan_sha256=plan["generation_plan_sha256"],
                registered_rows=len(plan["planned_rows"]), eligible_rows=len(plan["rows"]),
                provider_process_attempts=processes, python_model_initialization_attempts=initializations,
                python_models_loaded=loaded, parakeet_native_load_attempts=parakeet_loads,
                native_attempts=started_count, native_returns=return_count, captured_returns=captured,
                observations=rows, promotion_allowed=False, automatic_retries=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    for flag in ("root", "generation-plan", "generation-dir", "asset-lock", "rules", "output"):
        prepare_parser.add_argument("--" + flag, type=Path, required=True)
    for flag, default in (("per-call-seconds", 180), ("initialization-seconds", 300), ("total-seconds", 14400)):
        prepare_parser.add_argument("--" + flag, type=int, default=default)
    for name in ("preflight", "run", "index", "_worker"):
        child = commands.add_parser(name)
        child.add_argument("--root", type=Path, required=True)
        child.add_argument("--plan", type=Path, required=True)
        if name in ("run", "_worker"):
            child.add_argument("--expected-plan-sha256", required=True)
        if name != "preflight":
            child.add_argument("--output", type=Path, required=True)
        if name == "_worker":
            child.add_argument("--provider", choices=PROVIDERS, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        value = prepare(args.root, args.generation_plan, args.generation_dir, args.asset_lock, args.rules, args.output,
                        args.per_call_seconds, args.initialization_seconds, args.total_seconds)
    elif args.command == "preflight":
        value = preflight(args.root, read_json(args.plan))
    elif args.command == "run":
        value = run(args.root, args.plan, args.expected_plan_sha256, args.output)
    elif args.command == "index":
        value = index(args.root, read_json(args.plan), args.output)
    else:
        worker(args.root, args.plan, args.expected_plan_sha256, args.provider, args.output)
        return 0
    print(json.dumps(value, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
