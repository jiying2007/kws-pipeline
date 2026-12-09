"""One real, offline E1 native invocation; imports neural dependencies lazily.

No substitute waveform or success fixture exists here. The parent owns process
group deadlines and the one-attempt ledger. Python's actual inference boundary
and C++'s checked-token journal record the operands used by the native model.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import e1_experiment as e1


def native_line(log, marker):
    return e1.native_line(log, marker)


def identity(request):
    return dict(schema="kws-e1-actual-native-request-v1", request_sha256=e1.digest(request),
                runtime_sha256=e1.digest(request["runtime"]), input_text=request["row"]["input_text"],
                prompt_text=request["source"]["prompt_text"],
                reference_pcm_sha256=request["source"]["pcm_sha256"], native_attempts=1,
                normalization=False, denoise=False, retry_badcase=False,
                cfg_value=request["runtime"]["cfg_value"], inference_timesteps=request["runtime"]["inference_timesteps"])


def cpp_generate(request, output):
    runtime, row, source = request["runtime"], request["row"], request["source"]
    cap = e1.physical_cap_frames(request["cap_ms"], runtime)
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(runtime.get("library_paths", []))
    env["VOXCPM_BENCHMARK_DECODE_STEPS"] = str(cap)
    env["VOXCPM_BENCHMARK_IGNORE_STOP"] = "0"
    common = [runtime["binary"], "--model-path", runtime["model"], "--text", row["input_text"],
              "--prompt-text", source["prompt_text"], "--seed", str(row["native_seed"])]
    inspected = json.loads(subprocess.check_output([*common, "--inspect-input"], env=env))
    token_plan = {key: inspected[key] for key in ("target_ids", "conditioning_ids")}
    for values in token_plan.values():
        e1.need(type(values) is list and values and all(type(n) is int and n >= 0 for n in values),
                "native tokenizer returned invalid IDs")
    token_path = output / "token-plan.json"
    e1.write_once(token_path, token_plan)
    command = [*common, "--native-journal", "--prompt-audio", source["wav"]["path"],
               "--output", output / "mother.wav", "--backend", "cpu", "--threads", str(runtime["threads"]),
               "--inference-timesteps", str(runtime["inference_timesteps"]), "--cfg-value", str(runtime["cfg_value"]),
               "--token-plan", token_path]
    e1.write_once(output / "native_invocation.json", dict(argv=[str(x) for x in command],
                  controlled_environment={k: env[k] for k in ("VOXCPM_BENCHMARK_DECODE_STEPS", "VOXCPM_BENCHMARK_IGNORE_STOP", "LD_LIBRARY_PATH")}))
    with (output / "native.log").open("xb") as log:
        result = subprocess.run([str(x) for x in command], env=env, stdout=log, stderr=log, check=False)
    e1.need(result.returncode == 0, "C++ native generation failed; first return retained")
    raw_log = (output / "native.log").read_text(errors="strict")
    checked = native_line(raw_log, "V7_TOKEN_INPUT ")
    decode = native_line(raw_log, "V7_DECODE ")
    native = native_line(raw_log, "V7_NATIVE ")
    e1.need(checked.get("schema") == "voxcpm-research-checked-input-v1" and
            checked.get("token_plan_sha256") == e1.file_sha(token_path) and
            all(checked.get(k) == v for k, v in token_plan.items()), "actual native token plan mismatch")
    e1.need(checked.get("cap_rule") == "E1_UNIFORM_MAX_FRAMES" and checked.get("actual_max_frames") == cap
            and checked.get("natural_stop_enabled") is True, "E1 cap not observed at native boundary")
    e1.need(native.get("checked_token_input") == checked, "native capture does not bind checked inputs")
    e1.need(decode.get("target_tokens") == len(token_plan["target_ids"]) and decode.get("seed") == row["native_seed"],
            "native decode does not bind actual input/seed")
    wav = e1.wave_info(output / "mother.wav")
    frames = decode["generated_frames"]
    e1.need(type(frames) is int and frames > 0 and wav["samples"] % frames == 0, "native frame/sample mismatch")
    actual = identity(request)
    actual.update(input_ids=checked["target_ids"], conditioning_ids=checked["conditioning_ids"],
                  native_seed=decode["seed"], max_frames=decode["max_frames"], generated_frames=frames,
                  stop_step=decode["stop_step"], reached_frame_limit=decode["reached_frame_limit"],
                  stop_ignored=decode["stop_ignored"], sample_rate=wav["sample_rate"], frame_samples=wav["samples"] // frames,
                  cap_enforcement="native_decode_limit", capture_scope="checked_native_tokens_and_decode",
                  native_log_sha256=e1.file_sha(output / "native.log"), token_plan_sha256=e1.file_sha(token_path),
                  precision=runtime["precision"], model_initializations=1, tokenizer_inspections=1)
    e1.validate_cpp_capture(request, actual, output, wav)
    e1.write_once(output / "actual_request.json", actual)


def install_inference_capture(model, cap, expected_ids):
    """Observe real tensors and override the hidden text-length cap at one boundary.

    This intentionally changes only max_len. It is a new adapter identity, not
    a claim that the original upstream wrapper had a uniform cap.
    """
    original = model._inference
    capture = {"calls": 0}

    def wrapped(*args, **kwargs):
        capture["calls"] += 1
        e1.need(capture["calls"] == 1, "unexpected extra native inference/retry")
        text = args[0] if args else kwargs["text"]
        mask = args[1] if len(args) > 1 else kwargs["text_mask"]
        ids = text[0][mask[0].bool()].detach().cpu().tolist()
        e1.need(ids == expected_ids, "real inference tensor differs from prepared conditioning IDs")
        e1.need(kwargs.get("streaming") is False and kwargs.get("min_len") == 2, "changed natural stop policy")
        capture.update(conditioning_ids=ids, upstream_text_cap=kwargs["max_len"], actual_max_frames=cap,
                       cfg_value=kwargs["cfg_value"], inference_timesteps=kwargs["inference_timesteps"])
        kwargs["max_len"] = cap
        yield from original(*args, **kwargs)

    model._inference = wrapped
    return capture, original


def write_float_wav(path, values, rate):
    data = values.astype("<f4", copy=False).tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    with Path(path).open("xb") as stream:
        stream.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt)
        stream.write(b"data" + struct.pack("<I", len(data)) + data)


def python_generate(request, output):
    runtime, row, source = request["runtime"], request["row"], request["source"]
    code_root = Path(runtime["code_root"]).resolve()
    sys.path.insert(0, str(code_root))
    import torch
    import voxcpm
    package_root = Path(voxcpm.__file__).resolve().parent
    e1.need(package_root.is_relative_to(code_root), "loaded VoxCPM from an unregistered source tree")
    assets = {a["path"]: a["sha256"] for a in runtime["assets"]}
    for path in package_root.rglob("*.py"):
        e1.need(str(path.resolve()) in assets and e1.file_sha(path) == assets[str(path.resolve())],
                "imported Python source is not pinned: " + str(path))
    versions = {}
    for package, expected in runtime.get("packages", {}).items():
        versions[package] = importlib.metadata.version(package)
        e1.need(versions[package] == expected, "native dependency version changed: " + package)
    torch.set_num_threads(runtime["threads"])
    pipeline = voxcpm.VoxCPM.from_pretrained(runtime["model_dir"], local_files_only=True,
                load_denoiser=False, optimize=False, device="cpu")
    model = pipeline.tts_model
    e1.need(str(model.device) == "cpu" and str(model.config.dtype) == "float32", "E1 Python reference requires actual CPU F32")
    rate, frame = int(model.sample_rate), int(model.patch_size * model.chunk_size)
    e1.need((rate, frame) == (runtime["sample_rate"], runtime["frame_samples"]), "actual Python model frame geometry differs")
    cap = e1.physical_cap_frames(request["cap_ms"], runtime)
    expected_target = list(model.text_tokenizer(row["input_text"]))
    expected_conditioning = list(model.text_tokenizer(source["prompt_text"] + row["input_text"])) + [int(model.audio_start_token)]
    e1.write_once(output / "token-plan.json", dict(target_ids=expected_target, conditioning_ids=expected_conditioning))
    cache = model.build_prompt_cache(prompt_text=source["prompt_text"], prompt_wav_path=source["wav"]["path"])
    capture, original = install_inference_capture(model, cap, expected_conditioning)
    flags = []

    def stop_hook(_module, _args, result):
        flags.append(int(result.detach().argmax(dim=-1)[0].cpu().item()))

    handle = model.stop_head.register_forward_hook(stop_hook)
    generator = None
    try:
        generator = model._generate_with_prompt_cache(target_text=row["input_text"], prompt_cache=cache,
                    min_len=2, max_len=cap, inference_timesteps=runtime["inference_timesteps"],
                    cfg_value=runtime["cfg_value"], retry_badcase=False, retry_badcase_max_times=1,
                    retry_badcase_ratio_threshold=6.0, streaming=False, streaming_prefix_len=3, seed=row["native_seed"])
        wav, target_tokens, _features = next(generator)
        e1.need(target_tokens.detach().cpu().tolist() == expected_target and capture["calls"] == 1,
                "native output token binding or invocation count mismatch")
        values = wav.squeeze(0).detach().cpu().numpy()
        e1.need(values.ndim == 1, "unexpected native waveform shape")
        write_float_wav(output / "mother.wav", values, rate)
    finally:
        if generator is not None:
            generator.close()
        handle.remove()
        model._inference = original
    e1.need(model.last_successful_seed == row["native_seed"], "actual Python seed mismatch")
    stopped = [i for i, flag in enumerate(flags) if i > 2 and flag == 1]
    e1.need(not stopped or stopped[0] == len(flags) - 1, "native continued after natural stop")
    actual = identity(request)
    actual.update(input_ids=expected_target, conditioning_ids=capture["conditioning_ids"],
                  native_seed=int(model.last_successful_seed), max_frames=capture["actual_max_frames"],
                  generated_frames=len(flags), stop_step=stopped[0] if stopped else -1,
                  reached_frame_limit=len(flags) == cap, stop_ignored=False, sample_rate=rate, frame_samples=frame,
                  cap_enforcement="native_inference_boundary_override", capture_scope="native_tensors_and_stop_head",
                  upstream_text_cap=capture["upstream_text_cap"], native_stop_flags=flags,
                  precision=str(model.config.dtype), dependency_versions=versions,
                  cfg_value=capture["cfg_value"], inference_timesteps=capture["inference_timesteps"],
                  model_initializations=1, prompt_encoder_calls=1, implicit_warmup_calls=0)
    e1.write_once(output / "actual_request.json", actual)


def generate(request_path, output):
    request_path, output = Path(request_path).resolve(), Path(output).resolve()
    request = e1.read(request_path)
    e1.need(request.get("schema") == "kws-e1-native-invocation-v1", "E1 invocation required")
    for asset in request["runtime"]["assets"]:
        e1.verify_asset(asset)
    reference = e1.wave_info(e1.verify_asset(request["source"]["wav"]))
    e1.need(reference["pcm_sha256"] == request["source"]["pcm_sha256"], "actual reference changed")
    adapter = request["runtime"]["adapter"]
    if adapter == "voxcpm-cpp":
        cpp_generate(request, output)
    elif adapter == "voxcpm-python":
        python_generate(request, output)
    elif adapter == "native-command":
        # A registered existing heterogeneous adapter must capture its own native
        # operands and write mother.wav + actual_request.json. No fallback exists.
        command = [*request["runtime"]["command"], "--request", str(request_path), "--output", str(output)]
        subprocess.run(command, check=True)
    else:
        raise ValueError("unknown real source adapter")
    native = e1.wave_info(output / "mother.wav")
    e1.validate_actual(request, e1.read(output / "actual_request.json"), native)
    ffmpeg = e1.verify_asset(request["ffmpeg"])
    command = [str(ffmpeg), "-nostdin", "-v", "error", "-i", str(output / "mother.wav"),
               "-map_metadata", "-1", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-bitexact", str(output / "observed.wav")]
    subprocess.run(command, check=True)
    observed = e1.wave_info(output / "observed.wav")
    e1.write_once(output / "resample.json", dict(source_wav_sha256=native["wav_sha256"],
                  result_wav_sha256=observed["wav_sha256"], ffmpeg_sha256=request["ffmpeg"]["sha256"], argv=command))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.request, args.output)


if __name__ == "__main__":
    main()
