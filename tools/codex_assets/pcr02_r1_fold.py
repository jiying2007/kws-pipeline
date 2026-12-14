"""Recreate the fixed full-fit varied residual and fold it into a private R1 research pack."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

if __package__:
    from . import pcr02_r1_voice as voice
else:
    import pcr02_r1_voice as voice

a = voice.a
BASE = "e9a3c3360bab0485b309eb2a3ef50869a8e917f50f28dbfd30673f57a88c86bb"
RESIDUAL = "bf9af1381282a9c658408e443aa17e7462ab684ee6f51a5a9902cd68e9c5fc61"
FOLDED = "ccf833d469973d6d1b15d5c3939d02a80afd1bf15be725bf2e4777e14067c658"
PROBE = "0f169287e21c205abcc9e4e53ec13bbe92567fb02e5dd83b05070ac74a2ecb6d"


def merge_row(fp, packed, row, delta):
    if row not in (1462, 2093) or len(delta) != 141 or not all(math.isfinite(x) for x in delta):
        raise ValueError("Invalid research row")
    start = 4*(390474 + row*140)
    bias = 4*(754614 + row)
    q = 88 + 4*390474
    scale = q + 2601*140 + 4
    biases = scale + 2601*8
    exact = biases + 2601*4 + a.KEEP.index(row)*560
    if fp[start:start+560] != packed[exact:exact+560]:
        raise ValueError("Precise row drift")
    values = struct.unpack_from("<140f", fp, start)
    struct.pack_into("<140f", fp, start, *(v+d for v, d in zip(values, delta)))
    struct.pack_into("<f", fp, bias, struct.unpack_from("<f", fp, bias)[0]+delta[-1])
    # Quantize the rounded FP32 row with the original symmetric pack convention.
    values = struct.unpack_from("<140f", fp, start)
    s = max(map(abs, values))/127 or 1.0
    struct.pack_into("<140b", packed, q + row*140, *(round(v/s) for v in values))
    struct.pack_into("<d", packed, scale + row*8, s)
    packed[biases+4*row:biases+4*row+4] = fp[bias:bias+4]
    packed[exact:exact+560] = fp[start:start+560]


def fold(base, model, delta):
    if [sha256(b).hexdigest() for b in (base, model, delta)] != [BASE, a.MODEL, RESIDUAL]:
        raise ValueError("Unexpected fold inputs")
    fp, packed = bytearray(base), bytearray(model)
    for row, change in zip((1462, 2093), struct.iter_unpack("<141d", delta)):
        merge_row(fp, packed, row, change)
    packed[24:88] = sha256(fp).hexdigest().encode()
    if sha256(packed).hexdigest() != FOLDED:
        raise ValueError("Folded model drift")
    return bytes(packed)


def fit(root, model, probe):
    train, test, _ = voice.sources(root)
    fit_jobs, _ = voice.schedule(train, test, 0)
    with ProcessPoolExecutor(max_workers=4) as pool:
        views = dict(zip(fit_jobs, pool.map(voice.render, fit_jobs.values())))
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    indices = tuple(i for i, *_ in train)
    weights, _ = voice.train_heads(torch, model, probe, train, {"all": indices}, views)
    return weights[indices, "varied"]


def verify_controls(root, probe, replay, delta):
    controls = voice.full_controls(root, voice.sources(root)[0])

    def check(case):
        name, clip, ms = case
        pcm = clip if name == "raw64" else a.padded(clip, ms)
        _, study = a.run(probe, pcm, "--adapt", delta)
        result = subprocess.run([replay], input=pcm, capture_output=True, check=True, timeout=15)
        if b" model=" + FOLDED.encode() + b" " not in result.stderr:
            raise ValueError("Unexpected folded replay model")
        ids = a.parse_replay(result, pcm)
        def bounds(proc):
            return [s for s in proc.stderr.splitlines() if s.startswith(b"R1_BOUNDS ")]
        if study.stdout != result.stdout or bounds(study) != bounds(result):
            raise ValueError(f"Replay drift in {name} at {ms} ms")
        return name, len(ids)

    jobs = ((name, clip, ms) for name, _, clip in controls
            for ms in range(1 if name == "raw64" else 30))
    totals = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, events in pool.map(check, jobs):
            group = totals.setdefault(name, dict(cases=0, events=0))
            group["cases"] += 1
            group["events"] += events
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "probe", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-replay", type=Path, help="Check an existing folded host build")
    args = parser.parse_args()
    directory = args.root / "r1-input-3656b28"
    base = a.verified(directory / "model.f32le", BASE)
    model = a.verified(directory / "model-int8.r1hq8", a.MODEL)
    a.verified(args.probe, PROBE)
    if sys.byteorder != "little" or args.output.exists() or args.output.is_symlink():
        raise ValueError("Need a little-endian host and a fresh destination")
    report = dict(base=BASE, original=a.MODEL, expected_delta=RESIDUAL, dry_run=args.dry_run)
    if not args.dry_run:
        delta = fit(args.root, model, args.probe)
        packed = fold(base, model, delta)
        if args.verify_replay:
            report["matched"] = verify_controls(args.root, args.probe, args.verify_replay, delta)
        a.verified(args.probe, PROBE)
        report.update(source=packed[24:88].decode(), package=sha256(packed).hexdigest(),
                      size=len(packed))
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(packed)
        a.verified(args.output, report["package"])
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
