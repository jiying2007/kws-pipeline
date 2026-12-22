"""Pinned whole-WAV normalization for prospective corpus views, not ART.

No automatic binary discovery or download. Production callers must supply a
trusted local ffmpeg path and independently approved exact runtime identity.
The three-tap canary is fixture-only and deliberately not a speech resampler.
"""
from __future__ import annotations

import hashlib
import math
import struct
import subprocess
from pathlib import Path
from contract import canonical, need, sha, digest

FIXTURE_ID = "fixture-box3-48k-v1"
FFMPEG_ID = "ffmpeg-swr-pinned-v1"
SETTINGS = ("aresample=16000:resampler=swr:filter_size=32:phase_shift=10:"
            "linear_interp=1:exact_rational=1:cutoff=0.97:dither_method=none:"
            "filter_type=kaiser:kaiser_beta=9:async=0:first_pts=0")
ARGS = ("-hide_banner","-loglevel","error","-nostdin","-protocol_whitelist","pipe",
        "-f","wav","-i","pipe:0","-map","0:a:0","-vn","-sn","-dn",
        "-filter_threads","1","-threads","1","-af",SETTINGS,
        "-ac","1","-ar","16000","-acodec","pcm_s16le","-f","s16le","pipe:1")
PROFILE = {"algorithm":FFMPEG_ID,"args":list(ARGS),"sample_zero":"original-wav-sample-zero",
           "scale":"signed-PCM16-no-gain-no-dither","endpoint":"whole-clip-flush-then-right-zero-pad-no-trim"}
PROFILE_SHA = sha(canonical(PROFILE))


def sample_count(input_samples, rate):
    need(type(input_samples) is int and input_samples>0 and type(rate) is int and 8000<=rate<=48000,
         "NORMALIZATION_INPUT_SHAPE")
    return (input_samples*16000 + rate-1)//rate


def pad_exact(raw, window_samples):
    need(type(window_samples) is int and 16000<=window_samples<=64000 and window_samples%160==0,
         "NORMALIZATION_WINDOW")
    need(isinstance(raw,bytes) and len(raw)%2==0 and 0<len(raw)<=2*window_samples,
         "NORMALIZATION_NO_TRIM")
    return raw + bytes(2*window_samples-len(raw))


def fixture_box3(chunks):
    """48k PCM16 samples -> 16k; 3-sample mean, signed truncation toward zero.

    Incomplete final group zero padded ONLY at EOF, not on input-call boundaries.
    The integer kernel, [1,1,1]/3, is chosen for a transparent test canary,
    not for a deployable audio filter.
    """
    pending=[]; out=[]
    for chunk in chunks:
        need(isinstance(chunk,bytes) and len(chunk)%2==0,"FIXTURE_PCM_SHAPE")
        for (x,) in struct.iter_unpack("<h",chunk):
            pending.append(x)
            if len(pending)==3:
                v=sum(pending);out.append((abs(v)//3)*(1 if v>=0 else -1));pending.clear()
    if pending:
        v=sum(pending);out.append((abs(v)//3)*(1 if v>=0 else -1))
    return struct.pack("<"+"h"*len(out),*out)


def fixture_transform(pcm, rate, window_samples):
    need(rate==48000 and len(pcm)%2==0,"FIXTURE_48K_PCM")
    raw=fixture_box3((pcm,))
    need(len(raw)==2*sample_count(len(pcm)//2,rate),"FIXTURE_OUTPUT_COUNT")
    return pad_exact(raw,window_samples)


def _exec_path(path):
    p=Path(path)
    need(p.is_absolute() and p.is_file(),"TRUSTED_FFMPEG_ABSOLUTE_PATH")
    return p.resolve()


def ffmpeg_identity(path, *, expected_binary_sha256=None):
    """Observation only; caller approval/pin must be external to the packet.

    If an expected binary is supplied, reject mismatched bytes BEFORE executing
    even the version command. A trusted installed path is still required.
    """
    p=_exec_path(path)
    binary_sha=hashlib.sha256(p.read_bytes()).hexdigest()
    if expected_binary_sha256 is not None:
        need(digest(expected_binary_sha256) and binary_sha==expected_binary_sha256,
             "NORMALIZER_BINARY_PIN_MISMATCH")
    version=subprocess.run([str(p),"-version"],check=True,capture_output=True,timeout=10).stdout
    return {"binary_sha256":binary_sha,
            "version_stdout_sha256":sha(version),"profile_sha256":PROFILE_SHA}


def ffmpeg_recompute(wav_bytes, *, input_samples, input_rate, window_samples, path, trusted_runtime):
    """Recompute original bytes in one ffmpeg process, no per-chunk reset."""
    need(isinstance(trusted_runtime,dict) and set(trusted_runtime)==
         {"binary_sha256","version_stdout_sha256","profile_sha256"}
         and all(digest(x) for x in trusted_runtime.values())
         and trusted_runtime["profile_sha256"]==PROFILE_SHA,"TRUSTED_NORMALIZER_PIN_REQUIRED")
    need(ffmpeg_identity(path,expected_binary_sha256=trusted_runtime["binary_sha256"])==trusted_runtime,
         "NORMALIZER_RUNTIME_PIN_MISMATCH")
    need(isinstance(wav_bytes,bytes) and 0<len(wav_bytes)<=1_000_000,"NORMALIZER_INPUT_BOUND")
    want=sample_count(input_samples,input_rate)
    need(want<=window_samples,"NORMALIZATION_NO_TRIM")
    p=_exec_path(path)
    out=subprocess.run([str(p),*ARGS],input=wav_bytes,check=True,capture_output=True,timeout=10).stdout
    need(len(out)==2*want,"NORMALIZATION_EXPECTED_OUTPUT_COUNT")
    g=math.gcd(input_rate,16000)
    evidence={"runtime":dict(trusted_runtime),"input_rate":input_rate,"input_samples":input_samples,
              "ratio":[16000//g,input_rate//g],"output_samples":want,
              "window_samples":window_samples,"unpadded_pcm_sha256":sha(out),
              "normalized_pcm_sha256":sha(pad_exact(out,window_samples))}
    return pad_exact(out,window_samples),evidence
