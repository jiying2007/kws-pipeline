"""Bounded E1 acquisition, separate from the immutable R13/R17 gates.

prepare freezes an entire 84/288-row matrix; run executes missing attempts once.
A started but unreturned attempt is consumed, never retried. No observation,
training or promotion authority is issued by this module.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time

from paired_source import verify_reference_request_pair

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "e1_source_protocol.json"
ADAPTER = HERE / "e1_voxcpm.py"
PHONE_WORDS = {
    "MERO": "M EH1 R OW0", "VOSEN": "V OW1 S AH0 N", "MIRO": "M IY1 R OW0",
    "NERO": "N EH1 R OW0", "MEMO": "M EH1 M OW0", "BOSEN_S": "B OW1 S AH0 N",
    "BOSEN_Z": "B OW1 Z AH0 N", "VOZEN": "V OW1 Z AH0 N",
}
OPEN_INPUTS = {"OPEN_HEY": "{HH EY1} {F OW1 L D} {M AE1 P S}.",
               "OPEN_PLAIN": "{B IH1 G} {B L UW1} {T EH1 N T}.", "HEY": "{HH EY1}."}
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\Z")


def need(value, message):
    if not value:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            need(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def write_once(path, value):
    with Path(path).open("xb") as stream:
        stream.write(encoded(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def valid_sha(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) and value != "0" * 64


def validate_asset(asset):
    need(type(asset) is dict and set(asset) == {"path", "sha256"}, "exact asset path/hash required")
    need(type(asset["path"]) is str and Path(asset["path"]).is_absolute(), "absolute asset path required")
    need(valid_sha(asset["sha256"]), "nonzero asset SHA-256 required")


def verify_asset(asset):
    validate_asset(asset)
    path = Path(asset["path"])
    # A venv interpreter is normally a symlink. Keep its registered invocation
    # path (resolving it would discard venv semantics), but hash the actual bytes
    # reached through that path on every preflight and worker invocation.
    need(path.is_file(), "missing or nonregular asset: " + str(path))
    need(file_sha(path) == asset["sha256"], "asset bytes changed: " + str(path))
    return path


def wave_info(path):
    """Read original RIFF PCM16 or float32 without resampling or clipping."""
    data = Path(path).read_bytes()
    need(len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE", "RIFF WAVE required")
    need(struct.unpack_from("<I", data, 4)[0] + 8 == len(data), "truncated/trailing WAV bytes")
    chunks = {}
    offset = 12
    while offset < len(data):
        need(offset + 8 <= len(data), "truncated RIFF chunk")
        name, size = data[offset:offset + 4], struct.unpack_from("<I", data, offset + 4)[0]
        offset += 8
        need(offset + size <= len(data) and name not in chunks, "duplicate/truncated RIFF chunk")
        chunks[name] = data[offset:offset + size]
        offset += size + size % 2
    need(b"fmt " in chunks and len(chunks[b"fmt "]) >= 16 and b"data" in chunks, "missing WAV format/data")
    tag, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
    need(channels == 1 and rate > 0 and (tag, bits) in ((1, 16), (3, 32)), "mono PCM16/float32 required")
    need(align == bits // 8 and byte_rate == rate * align, "invalid WAV alignment")
    pcm = chunks[b"data"]
    need(pcm and len(pcm) % align == 0, "empty/truncated PCM")
    values = array("h" if tag == 1 else "f")
    values.frombytes(pcm)
    if sys.byteorder != "little":
        values.byteswap()
    scale = 32768.0 if tag == 1 else 1.0
    need(all(math.isfinite(x) for x in values), "nonfinite native waveform")
    return dict(wav_sha256=hashlib.sha256(data).hexdigest(), pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                samples=len(values), sample_rate=rate, encoding="pcm16le" if tag == 1 else "float32le",
                peak=max(abs(x / scale) for x in values),
                rms=math.sqrt(sum((x / scale) ** 2 for x in values) / len(values)))


def physical_cap_frames(cap_ms, runtime):
    need(type(cap_ms) is int and 0 < cap_ms <= 30000, "physical cap must be 1..30000 ms")
    rate, frame = runtime["sample_rate"], runtime["frame_samples"]
    need(type(rate) is int and rate > 0 and type(frame) is int and frame > 0, "native frame geometry required")
    numerator, denominator = cap_ms * rate, 1000 * frame
    need(numerator % denominator == 0, "cap must be exactly representable in every native frame geometry")
    count = numerator // denominator
    need(4 <= count <= 2000, "native cap outside supported decode range")
    return count


def validate_config(config):
    protocol = read(PROTOCOL)
    need(config.get("schema") == "kws-e1-source-config-v1", "new E1 config required")
    stage = config.get("stage")
    need(stage in protocol["stages"], "E1-A or E1-B required")
    spec = protocol["stages"][stage]
    need(IDENTIFIER.fullmatch(config.get("study_id", "")), "safe unique study ID required")
    need(config.get("strict_synthetic_only") is True, "strict synthetic-only required")
    need(config.get("automatic_retries") == 0, "automatic retries are forbidden")
    need(valid_sha(config.get("evidence_rule_sha256")), "observation rule must be frozen before generation")
    need(type(config.get("reserved_ancestors")) is list, "explicit reserved ancestor list required")
    budgets = config["budget"]
    need(budgets.get("waveforms") == spec["waveforms"] and budgets.get("observer_calls") == spec["observer_calls"],
         "budget must preserve the registered complete matrix")
    for field in ("per_call_seconds", "total_seconds"):
        need(type(budgets.get(field)) is int and budgets[field] > 0, "positive time budget required")
    need(budgets["per_call_seconds"] <= budgets["total_seconds"], "call exceeds total budget")
    validate_asset(config["ffmpeg"])
    runtimes, sources = config["runtimes"], config["sources"]
    need(type(runtimes) is list and len(runtimes) == spec["runtimes"], "complete runtime roster required")
    need(type(sources) is list, "fixed source roster required")
    runtime_ids, source_ids, roots = set(), set(), {}
    for source in sources:
        sid = source.get("source_id", "")
        need(IDENTIFIER.fullmatch(sid) and sid not in source_ids, "unique source ID required")
        source_ids.add(sid)
        need(source.get("origin") == "synthetic" and source.get("neutral") is True,
             "only synthetic neutral references are supported")
        need(source.get("original_role") in ("train", "development", "e1-confirmation"),
             "CAL/LOCKED sources cannot be opened for E1")
        need(type(source.get("prompt_text")) is str and source["prompt_text"].strip(), "reference transcript required")
        need(not re.search(r"mero|vosen", source["prompt_text"], re.I), "reference contains target spelling")
        need(bool(source.get("rights_ref")) and valid_sha(source.get("provenance_sha256")), "source provenance required")
        validate_asset(source["wav"])
        need(valid_sha(source.get("pcm_sha256")), "source PCM identity required")
        ancestors = source.get("ancestor_ids")
        need(type(ancestors) is list and ancestors and len(ancestors) == len(set(ancestors))
             and all(type(x) is str and x for x in ancestors), "complete ancestor identities required")
        need(not set(ancestors) & set(config["reserved_ancestors"]), "reserved source ancestor reused")
        for ancestor in (*ancestors, "pcm:" + source["pcm_sha256"]):
            need(ancestor not in roots, "source roster contains shared ancestor/PCM")
            roots[ancestor] = sid
    for runtime in runtimes:
        rid = runtime.get("runtime_id", "")
        need(IDENTIFIER.fullmatch(rid) and rid not in runtime_ids, "unique runtime ID required")
        runtime_ids.add(rid)
        need(runtime.get("adapter") in ("voxcpm-python", "voxcpm-cpp", "native-command"), "unsupported real adapter")
        need(type(runtime.get("engine_family")) is str and runtime["engine_family"], "engine family required")
        need(valid_sha(runtime.get("model_lineage_sha256")), "common model lineage pin required")
        need(type(runtime.get("source_ids")) is list and len(runtime["source_ids"]) == spec["sources_per_runtime"]
             and len(set(runtime["source_ids"])) == spec["sources_per_runtime"]
             and set(runtime["source_ids"]) <= source_ids, "complete unique runtime source list required")
        need(type(runtime.get("threads")) is int and runtime["threads"] > 0, "thread budget required")
        need(type(runtime.get("inference_timesteps")) is int and 1 <= runtime["inference_timesteps"] <= 100,
             "fixed inference timesteps required")
        need(type(runtime.get("cfg_value")) in (int, float) and math.isfinite(runtime["cfg_value"]), "finite CFG required")
        need(type(runtime.get("assets")) is list and runtime["assets"], "native asset inventory required")
        for asset in runtime["assets"]:
            validate_asset(asset)
        paths = {a["path"] for a in runtime["assets"]}
        need(len(paths) == len(runtime["assets"]), "duplicate runtime asset path")
        need(runtime.get("python") in paths, "worker interpreter must be byte pinned")
        if runtime["adapter"] == "voxcpm-cpp":
            need(runtime.get("binary") in paths and runtime.get("model") in paths, "native binary/GGUF must be pinned")
        if runtime["adapter"] == "voxcpm-python":
            need(type(runtime.get("model_dir")) is str and type(runtime.get("code_root")) is str,
                 "local Python model/code paths required")
            for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
                need(str(Path(runtime["model_dir"]) / name) in paths, "model/tokenizer inventory missing " + name)
            need(any(str(Path(runtime["model_dir"]) / n) in paths for n in ("audiovae.pth", "audiovae.safetensors")),
                 "AudioVAE weight pin required")
        if runtime["adapter"] == "native-command":
            need(type(runtime.get("command")) is list and runtime["command"] and runtime["command"][0] in paths,
                 "pinned real heterogeneous command required")
            need(type(runtime.get("native_programs")) is dict and
                 set(runtime["native_programs"]) == set(protocol["conditions"]) | {"PARTIAL_VOSEN"},
                 "heterogeneous native phoneme mapping required")
        physical_cap_frames(config["cap_ms"], runtime)
    need({sid for r in runtimes for sid in r["source_ids"]} == source_ids, "unconsumed sources in frozen roster")
    if stage == "E1-A":
        need(len(source_ids) == 2 and all(r["source_ids"] == runtimes[0]["source_ids"] for r in runtimes),
             "E1-A implementations must share the same two ordered references")
        need(Counter((r["adapter"], r["precision"]) for r in runtimes) ==
             Counter({("voxcpm-python", "F32"): 1, ("voxcpm-cpp", "F32"): 1, ("voxcpm-cpp", "Q8_0"): 1}),
             "E1-A requires Python reference, C++ F32 and C++ Q8")
        need(len({r["engine_family"] for r in runtimes}) == 1 and
             len({r["model_lineage_sha256"] for r in runtimes}) == 1, "same VoxCPM model lineage required")
        need(len({(r["cfg_value"], r["inference_timesteps"]) for r in runtimes}) == 1,
             "E1-A cannot confound CFG or inference timesteps")
    else:
        need(len(source_ids) == 12 and len({r["engine_family"] for r in runtimes}) == 2,
             "E1-B requires two families and twelve distinct synthetic source ancestors")
        need(sum(r["adapter"] in ("voxcpm-python", "voxcpm-cpp") for r in runtimes) == 1,
             "E1-B needs one selected VoxCPM implementation and one heterogeneous engine")
        need(valid_sha(config.get("e1_a_summary_sha256")), "freeze E1-A selection before E1-B")
    return protocol, spec


def make_plan(config):
    protocol, spec = validate_config(config)
    rows = []
    by_source = {s["source_id"]: s for s in config["sources"]}
    for runtime in config["runtimes"]:
        for index, sid in enumerate(runtime["source_ids"]):
            for repeat in range(spec["repetitions"]):
                seed_domain = "shared-implementation" if config["stage"] == "E1-A" else runtime["runtime_id"]
                seed = int(digest([config["study_id"], seed_domain, sid, repeat])[:8], 16) % (2**31 - 1) + 1
                cells = [(c, "phoneme") for c in protocol["conditions"]]
                cells += [(c, "spelling") for c in protocol["targets"][:spec["spelling_controls"]]]
                for condition, arm in cells:
                    partial = "MERO" if (index + repeat) % 2 == 0 else "VOSEN"
                    if arm == "spelling":
                        text = "Hey " + condition.title() + "."
                    elif condition in PHONE_WORDS:
                        text = "{HH EY1} {" + PHONE_WORDS[condition] + "}."
                    elif condition == "PARTIAL":
                        text = "{HH EY1} {" + ("M EH1" if partial == "MERO" else "V OW1") + "}."
                    else:
                        text = OPEN_INPUTS[condition]
                    if runtime["adapter"] == "native-command":
                        key = "PARTIAL_VOSEN" if condition == "PARTIAL" and partial == "VOSEN" else condition
                        text = runtime["native_programs"][key]
                        need(type(text) is str and text, "nonempty real native program required")
                    row = dict(runtime_id=runtime["runtime_id"], source_id=sid, condition_id=condition,
                               arm=arm, replicate=repeat, native_seed=seed, input_text=text,
                               ancestor_ids=by_source[sid]["ancestor_ids"], partial_family=partial if condition == "PARTIAL" else None)
                    row["row_id"] = digest([config["study_id"], row])[:32]
                    rows.append(row)
    need(len(rows) == spec["waveforms"] and len({r["row_id"] for r in rows}) == len(rows), "matrix denominator")
    if config["stage"] == "E1-A":
        # A fixed interleaving gives a bounded prefix all three implementations;
        # it does not select rows after their acoustic results are known.
        runtime_order = {r["runtime_id"]: i for i, r in enumerate(config["runtimes"])}
        source_order = {sid: i for i, sid in enumerate(config["runtimes"][0]["source_ids"])}
        condition_order = {c: i for i, c in enumerate(protocol["conditions"])}
        rows.sort(key=lambda r: (source_order[r["source_id"]], r["arm"] == "spelling",
                                condition_order[r["condition_id"]], runtime_order[r["runtime_id"]]))
    return dict(schema="kws-e1-source-plan-v1", protocol_sha256=file_sha(PROTOCOL), config=config,
                evidence_rule_sha256=config["evidence_rule_sha256"], config_sha256=digest(config),
                rows=rows, row_count=len(rows), stage=config["stage"], controller_sha256=file_sha(__file__),
                adapter_sha256=file_sha(ADAPTER), pair_verifier_sha256=file_sha(HERE / "paired_source.py"),
                training_authority=False, promotion_allowed=False,
                source_calls_at_preparation=0)


def validate_plan(plan):
    need(plan == make_plan(plan["config"]), "plan, code or complete matrix changed since registration")
    return plan


def preflight(plan):
    validate_plan(plan)
    seen = set()
    for asset in [plan["config"]["ffmpeg"], *[a for r in plan["config"]["runtimes"] for a in r["assets"]]]:
        identity = (asset["path"], asset["sha256"])
        if identity not in seen:
            verify_asset(asset)
            seen.add(identity)
    for source in plan["config"]["sources"]:
        info = wave_info(verify_asset(source["wav"]))
        need(info["pcm_sha256"] == source["pcm_sha256"] and info["rms"] > 0, "source PCM mismatch or silence")
    return dict(schema="kws-e1-preflight-v1", checked_assets=len(seen), source_references=len(plan["config"]["sources"]),
                source_calls=0, model_initializations=0, ready=True, training_authority=False)


def run_process(command, log_path, timeout, env):
    start = time.monotonic()
    process, timed_out = None, False
    with Path(log_path).open("xb") as log:
        try:
            process = subprocess.Popen([str(x) for x in command], stdout=log, stderr=log,
                                       env=env, start_new_session=True)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
        except BaseException:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    return dict(returncode=code, timed_out=timed_out, elapsed_seconds=time.monotonic() - start)


def validate_actual(request, actual, native):
    runtime = request["runtime"]
    need(actual.get("schema") == "kws-e1-actual-native-request-v1", "actual native boundary record missing")
    need(actual.get("request_sha256") == digest(request) and actual.get("runtime_sha256") == digest(runtime),
         "actual request not bound to frozen row/runtime")
    need(actual.get("input_text") == request["row"]["input_text"] and
         actual.get("prompt_text") == request["source"]["prompt_text"] and
         actual.get("reference_pcm_sha256") == request["source"]["pcm_sha256"], "actual text/reference changed")
    need(actual.get("native_seed") == request["row"]["native_seed"] and actual.get("native_attempts") == 1,
         "native seed/retry changed")
    need(actual.get("cfg_value") == runtime["cfg_value"] and
         actual.get("inference_timesteps") == runtime["inference_timesteps"] and
         actual.get("normalization") is False and actual.get("denoise") is False and actual.get("retry_badcase") is False,
         "actual sampling/preprocessing differs from registered controls")
    for field in ("input_ids", "conditioning_ids"):
        ids = actual.get(field)
        need(type(ids) is list and ids and all(type(i) is int and i >= 0 for i in ids), "missing actual token IDs")
    cap = physical_cap_frames(request["cap_ms"], runtime)
    need(actual.get("max_frames") == cap and actual.get("stop_ignored") is False,
         "text-derived cap or ignored stop policy")
    frames = actual.get("generated_frames")
    need(type(frames) is int and 4 <= frames <= cap and actual.get("sample_rate") == runtime["sample_rate"]
         and actual.get("frame_samples") == runtime["frame_samples"], "actual native geometry mismatch")
    need(native["sample_rate"] == runtime["sample_rate"] and native["samples"] == frames * runtime["frame_samples"],
         "native waveform does not match actual frame geometry")
    need(actual.get("reached_frame_limit") is False and frames < cap and actual.get("stop_step") == frames - 1,
         "frame-limited or abnormal first return")
    limit = 32767 / 32768 if native.get("encoding") == "pcm16le" else 1.0
    need(native["rms"] > 0 and native["peak"] < limit, "silent/nonfinite/full-scale first return")


def native_line(log, marker):
    rows = [line[len(marker):] for line in log.splitlines() if line.startswith(marker)]
    need(len(rows) == 1, "expected exactly one native record: " + marker)
    return json.loads(rows[0])


def validate_cpp_capture(request, actual, folder, native):
    """Reparse the native journal instead of trusting the adapter's summary."""
    folder = Path(folder)
    raw = (folder / "native.log").read_text(errors="strict")
    checked, decode, acquisition = (native_line(raw, marker) for marker in
                                    ("V7_TOKEN_INPUT ", "V7_DECODE ", "V7_NATIVE "))
    token_plan = read(folder / "token-plan.json")
    runtime, source = request["runtime"], request["source"]
    pins = {a["path"]: a["sha256"] for a in runtime["assets"]}
    cap = physical_cap_frames(request["cap_ms"], runtime)
    need(actual.get("native_log_sha256") == file_sha(folder / "native.log") and
         actual.get("token_plan_sha256") == file_sha(folder / "token-plan.json"), "native capture bytes changed")
    need(set(token_plan) == {"target_ids", "conditioning_ids"} and
         checked.get("schema") == "voxcpm-research-checked-input-v1" and
         checked.get("token_plan_sha256") == actual["token_plan_sha256"] and
         all(checked.get(k) == v for k, v in token_plan.items()) and
         checked.get("actual_max_frames") == cap and checked.get("cap_rule") == "E1_UNIFORM_MAX_FRAMES" and
         checked.get("natural_stop_enabled") is True, "actual checked native inputs/cap differ")
    need(actual["input_ids"] == checked["target_ids"] and actual["conditioning_ids"] == checked["conditioning_ids"]
         and acquisition.get("target_ids") == checked["target_ids"] and
         acquisition.get("conditioning_ids") == checked["conditioning_ids"], "actual IDs not bound to native tensors")
    fields = ("max_frames", "generated_frames", "stop_step", "reached_frame_limit", "stop_ignored")
    need(all(decode.get(k) == actual[k] for k in fields) and
         decode.get("seed") == actual["native_seed"] and decode.get("target_tokens") == len(actual["input_ids"]),
         "native decode summary differs")
    need(acquisition.get("schema") == "voxcpm-native-acquisition-v1" and
         acquisition.get("checked_token_input") == checked and acquisition.get("decode") == decode and
         acquisition.get("binary_sha256") == pins[runtime["binary"]] and
         acquisition.get("gguf_sha256") == pins[runtime["model"]] and acquisition.get("backend") == "cpu",
         "native binary/model/capture identity differs")
    need(acquisition.get("prompt_pcm_sha256") == source["pcm_sha256"] and
         acquisition.get("effective_text_sha256") == hashlib.sha256(request["row"]["input_text"].encode()).hexdigest() and
         acquisition.get("prompt_text_sha256") == hashlib.sha256(source["prompt_text"].encode()).hexdigest() and
         all(acquisition.get(k) == runtime[k] for k in ("cfg_value", "inference_timesteps", "threads")),
         "native text/reference/sampling differs")
    need(acquisition.get("mother_wav_sha256") == native["wav_sha256"] and
         acquisition.get("mother_pcm_sha256") == native["pcm_sha256"] and
         acquisition.get("samples") == native["samples"] and acquisition.get("rate") == native["sample_rate"] and
         acquisition.get("channels") == 1, "native journal does not bind saved mother PCM")


def make_request(plan, plan_sha, row):
    runtime = next(r for r in plan["config"]["runtimes"] if r["runtime_id"] == row["runtime_id"])
    source = next(s for s in plan["config"]["sources"] if s["source_id"] == row["source_id"])
    return dict(schema="kws-e1-native-invocation-v1", plan_sha256=plan_sha, row=row,
                runtime=runtime, source=source, cap_ms=plan["config"]["cap_ms"], ffmpeg=plan["config"]["ffmpeg"])


def receipt_from_files(plan, plan_sha, output, row):
    folder = Path(output) / "attempts" / row["row_id"]
    request = make_request(plan, plan_sha, row)
    need(read(folder / "request.json") == request, "invocation input changed")
    started, returned = read(folder / "started.json"), read(folder / "returned.json")
    need(started.get("plan_sha256") == plan_sha and started.get("row_sha256") == digest(row)
         and started.get("request_sha256") == digest(request) and started.get("attempt") == 1,
         "immutable start does not bind invocation")
    need(returned.get("returncode") == 0 and returned.get("timed_out") is False and returned.get("attempt") == 1,
         "native worker failed/timed out")
    actual = read(folder / "actual_request.json")
    native, observed = wave_info(folder / "mother.wav"), wave_info(folder / "observed.wav")
    validate_actual(request, actual, native)
    if request["runtime"]["adapter"] == "voxcpm-cpp":
        validate_cpp_capture(request, actual, folder, native)
    elif request["runtime"]["adapter"] == "voxcpm-python":
        flags = actual.get("native_stop_flags")
        need(type(flags) is list and len(flags) == actual["generated_frames"] and
             all(type(x) is int and x in (0, 1) for x in flags) and
             [i for i, x in enumerate(flags) if i > 2 and x] == [actual["stop_step"]], "actual Python stop capture inconsistent")
    need(observed["sample_rate"] == 16000 and observed["encoding"] == "pcm16le", "real 16k resample missing")
    need(abs(observed["samples"] / 16000 - native["samples"] / native["sample_rate"]) <= 1 / 16000,
         "resampler changed native duration")
    resample = read(folder / "resample.json")
    need(resample.get("source_wav_sha256") == native["wav_sha256"] and
         resample.get("result_wav_sha256") == observed["wav_sha256"] and
         resample.get("ffmpeg_sha256") == request["ffmpeg"]["sha256"], "resample custody mismatch")
    return dict(schema="kws-e1-source-receipt-v1", verified=True, plan_sha256=plan_sha,
                row_sha256=digest(row), actual_request_sha256=file_sha(folder / "actual_request.json"),
                native_wav_sha256=native["wav_sha256"], native_pcm_sha256=native["pcm_sha256"],
                observer_wav_sha256=observed["wav_sha256"], observer_pcm_sha256=observed["pcm_sha256"],
                sample_rate=native["sample_rate"], samples=native["samples"], observer_samples=observed["samples"],
                source_id=row["source_id"], ancestor_ids=row["ancestor_ids"], runtime_sha256=digest(request["runtime"]),
                evidence_rule_sha256=plan["evidence_rule_sha256"], training_authority=False, pronunciation_verified=False)


def verify_receipt(plan, plan_sha, output, row_id):
    """Independently recompute a successful receipt from its actual byte evidence."""
    validate_plan(plan)
    need(valid_sha(plan_sha) and plan_sha == hashlib.sha256(encoded(plan) + b"\n").hexdigest(),
         "canonical original plan byte hash required")
    need(read(Path(output) / "PLAN_BINDING.json")["plan_sha256"] == plan_sha, "study directory binding mismatch")
    matches = [r for r in plan["rows"] if r["row_id"] == row_id]
    need(len(matches) == 1, "row is not in registered complete matrix")
    recomputed = receipt_from_files(plan, plan_sha, output, matches[0])
    need(read(Path(output) / "attempts" / row_id / "receipt.json") == recomputed, "receipt cannot be recomputed")
    return recomputed


def summarize(plan, output):
    attempted, returned, verified, unknown = 0, 0, 0, 0
    elapsed, statuses = 0.0, []
    for row in plan["rows"]:
        folder = Path(output) / "attempts" / row["row_id"]
        if not folder.exists():
            statuses.append(dict(row_id=row["row_id"], status="NOT_RUN"))
            continue
        attempted += 1
        started = read(folder / "started.json")
        need(started.get("row_sha256") == digest(row) and started.get("attempt") == 1,
             "attempt ledger changed or rebound")
        if not (folder / "returned.json").is_file():
            unknown += 1
            elapsed += plan["config"]["budget"]["per_call_seconds"]
            statuses.append(dict(row_id=row["row_id"], status="UNKNOWN_CONSUMED"))
            continue
        result = read(folder / "returned.json")
        returned += 1
        seconds = result["elapsed_seconds"]
        need(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0, "invalid consumed time")
        elapsed += seconds
        ok = False
        if (folder / "receipt.json").is_file() and read(folder / "receipt.json").get("verified") is True:
            binding = read(Path(output) / "PLAN_BINDING.json")
            ok = read(folder / "receipt.json") == receipt_from_files(plan, binding["plan_sha256"], output, row)
            need(ok, "previous successful receipt no longer verifies")
        verified += int(ok)
        statuses.append(dict(row_id=row["row_id"], status="VERIFIED_NATIVE_RETURN" if ok else "FAILED_CONSUMED"))
    return dict(schema="kws-e1-source-summary-v1", stage=plan["stage"], planned=len(plan["rows"]), attempted=attempted,
                returned=returned, verified=verified, unknown_consumed=unknown, failed=returned-verified,
                not_run=len(plan["rows"])-attempted, charged_seconds=elapsed, automatic_retries=0,
                model_initialization_attempts=attempted, observer_calls=0, rows=statuses,
                acquisition_complete=verified == len(plan["rows"]), pronunciation_verified=False,
                training_authority=False, promotion_allowed=False)


def execute(plan_path, expected_sha, output, max_new_attempts=None):
    plan_path, output = Path(plan_path), Path(output)
    need(valid_sha(expected_sha) and file_sha(plan_path) == expected_sha, "explicit frozen plan SHA required")
    plan = validate_plan(read(plan_path))
    preflight(plan)
    output.mkdir(mode=0o700, exist_ok=True)
    lock = (output / "LOCK").open("ab")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = output / "PLAN_BINDING.json"
        identity = dict(plan_sha256=expected_sha, study_id=plan["config"]["study_id"])
        if binding.exists():
            need(read(binding) == identity, "attempt directory belongs to another study")
        else:
            write_once(binding, identity)
        (output / "attempts").mkdir(exist_ok=True)
        known = {r["row_id"] for r in plan["rows"]}
        need({p.name for p in (output / "attempts").iterdir()} <= known, "unknown attempt directory")
        need(max_new_attempts is None or type(max_new_attempts) is int and max_new_attempts > 0,
             "positive bounded prefix required")
        new_attempts = 0
        for row in plan["rows"]:
            summary = summarize(plan, output)
            folder = output / "attempts" / row["row_id"]
            if folder.exists():
                continue  # Failed and unknown consumed attempts are never retried.
            if max_new_attempts is not None and new_attempts >= max_new_attempts:
                break
            remaining = plan["config"]["budget"]["total_seconds"] - summary["charged_seconds"]
            if remaining < plan["config"]["budget"]["per_call_seconds"]:
                break
            request = make_request(plan, expected_sha, row)
            folder.mkdir(mode=0o700)
            write_once(folder / "request.json", request)
            write_once(folder / "started.json", dict(plan_sha256=expected_sha, row_sha256=digest(row),
                       request_sha256=digest(request), attempt=1, started_unix_ns=time.time_ns()))
            new_attempts += 1
            result = None
            launch_start = time.monotonic()
            try:
                env = dict(PATH="/usr/bin:/bin", LANG="C.UTF-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           OMP_NUM_THREADS=str(request["runtime"]["threads"]), PYTHONHASHSEED="0")
                result = run_process([request["runtime"]["python"], "-B", ADAPTER, "--request", folder / "request.json",
                                      "--output", folder], folder / "worker.log",
                                     plan["config"]["budget"]["per_call_seconds"], env)
                write_once(folder / "returned.json", dict(result, attempt=1))
                computed = receipt_from_files(plan, expected_sha, output, row)
                peers = [r for r in plan["rows"] if r["row_id"] != row["row_id"] and
                         all(r[k] == row[k] for k in ("runtime_id", "source_id", "replicate"))]
                for peer in peers:
                    peer_folder = output / "attempts" / peer["row_id"]
                    if (peer_folder / "receipt.json").is_file() and read(peer_folder / "receipt.json").get("verified") is True:
                        pair = verify_reference_request_pair(read(peer_folder / "actual_request.json"),
                                                             read(folder / "actual_request.json"))
                        write_once(folder / "paired_controls.json", dict(pair, peer_row_id=peer["row_id"]))
                        break
                write_once(folder / "receipt.json", computed)
            except (ValueError, OSError, KeyError) as error:
                if result is None and not (folder / "returned.json").exists():
                    write_once(folder / "returned.json", dict(returncode=None,
                               elapsed_seconds=time.monotonic()-launch_start, timed_out=False,
                               launch_error=str(error), attempt=1))
                if not (folder / "receipt.json").exists():
                    write_once(folder / "receipt.json", dict(schema="kws-e1-source-receipt-v1", verified=False,
                               plan_sha256=expected_sha, row_sha256=digest(row), failure_reason=str(error),
                               training_authority=False))
            print(json.dumps({"row_id": row["row_id"], "attempted": True}, sort_keys=True), flush=True)
        summary = summarize(plan, output)
        summary["plan_sha256"] = expected_sha
        write_once(output / ("SUMMARY-" + str(time.time_ns()) + ".json"), summary)
        return summary
    finally:
        lock.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    q = modes.add_parser("prepare")
    q.add_argument("--config", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q = modes.add_parser("preflight")
    q.add_argument("--plan", type=Path, required=True)
    q = modes.add_parser("run")
    q.add_argument("--plan", type=Path, required=True)
    q.add_argument("--plan-sha256", required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--execute", action="store_true", required=True)
    q.add_argument("--max-new-attempts", type=int, help="Execute only this many next unstarted rows; all denominators remain fixed")
    a = p.parse_args()
    if a.mode == "prepare":
        plan = make_plan(read(a.config))
        write_once(a.output, plan)
        result = dict(plan_sha256=file_sha(a.output), planned=plan["row_count"], model_calls=0)
    elif a.mode == "preflight":
        result = preflight(read(a.plan))
    else:
        result = execute(a.plan, a.plan_sha256, a.output, a.max_new_attempts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
