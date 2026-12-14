"""Fit two frozen-body R1 rows with shared reflected rooms and matched negative anchors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

if __package__:
    from . import pcr02_r1_fold as fold
else:
    import pcr02_r1_fold as fold

v = fold.voice
a = v.a
ROOMS = (912201, 912202, 912203)
NEG = (a.LABELS["你好你好"], a.LABELS["窝小窝"])


def pack(base, model, delta):
    if (sha256(base).hexdigest() != fold.BASE or sha256(model).hexdigest() != a.MODEL
            or len(delta) != 2*141*8):
        raise ValueError("Invalid fit input")
    fp, output = bytearray(base), bytearray(model)
    for row, weights in zip((1462, 2093), struct.iter_unpack("<141d", delta)):
        fold.merge_row(fp, output, row, weights)
    output[24:88] = sha256(fp).hexdigest().encode()
    return bytes(output)


def schedule(train, test):
    jobs, _ = v.schedule(train, test, 0)
    jobs = {k: job for k, job in jobs.items() if k[1] == "varied"}
    if set(ROOMS).intersection(seed for _, seed, _ in jobs.values()):
        raise ValueError("Duplicate room")
    for i, _, _, pcm in train:
        for n, seed in enumerate(ROOMS):
            jobs[i, "room", n] = pcm, seed, v.FIXED
    return jobs


def branches(baseline, raw, delta):
    result = {"guard": delta, "raw": raw}
    for name, weights in list(result.items()):
        for row, mixed in v.single_rows(baseline, weights).items():
            result[name + "_" + row] = mixed
    return result


def fit(train, jobs, probe, model, *, ablate=False):
    with ProcessPoolExecutor(4) as pool:
        views = dict(zip(jobs, pool.map(v.render, jobs.values())))
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    head = a.classifier(torch, bytearray(model))
    anchors, clean, varied, rooms, guard = [], [], [], [], []
    for i, _, seq, pcm in train:
        def extract(data):
            return (*a.features(torch, head, probe, data), seq)
        anchors.append(extract(pcm))
        clean.append(extract(a.padded(pcm)))
        for n in range(2):
            varied.append(extract(a.padded(views[i, "varied", n])))
        for n in range(len(ROOMS)):
            rooms.append(extract(a.padded(views[i, "room", n])))
            if seq in NEG:
                guard.append(rooms[-1][0])
        if seq in NEG:
            guard.extend([anchors[-1][0], clean[-1][0]])
    samples = anchors + clean + varied
    baseline, before = a.fit(torch, samples, anchors)
    if sha256(baseline).hexdigest() != fold.RESIDUAL:
        raise ValueError("Varied control did not reproduce")
    raw, after = a.fit(torch, samples + rooms, anchors)
    delta, stats = v.constrain(torch, baseline, raw, guard)
    weights = branches(baseline, raw, delta) if ablate else delta
    return weights, dict(baseline=before, augmented=after, constrained=stats,
                       guard_clips=len(guard), torch=torch.__version__,
                       audio=sha256(b"".join(sha256(p).digest() for p in views.values())).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "probe", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ablate", action="store_true",
                        help="Write all six fits in a fresh directory at --output")
    args = parser.parse_args()
    directory = args.root / "r1-input-3656b28"
    base = a.verified(directory / "model.f32le", fold.BASE)
    model = a.verified(directory / "model-int8.r1hq8", a.MODEL)
    a.verified(args.probe, fold.PROBE)
    if sys.byteorder != "little" or args.output.exists() or args.output.is_symlink():
        raise ValueError("Need little-endian host and fresh output")
    train, test, _ = v.sources(args.root)
    jobs = schedule(train, test)
    report = dict(rooms=ROOMS, sources=len(train), rendered=len(jobs), dry_run=args.dry_run)
    if not args.dry_run:
        delta, stats = fit(train, jobs, args.probe, model, ablate=args.ablate)
        a.verified(args.probe, fold.PROBE)
        report.update(stats)
        variants = delta if args.ablate else {"guard": delta}
        if args.ablate:
            args.output.mkdir(mode=0o700)
            report["variants"] = {}
        for name, weights in variants.items():
            packed = pack(base, model, weights)
            identity = dict(source=packed[24:88].decode(), package=sha256(packed).hexdigest())
            if args.ablate:
                report["variants"][name] = identity
                path = args.output / (name + ".r1hq8")
            else:
                report.update(identity)
                path = args.output
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(packed)
            a.verified(path, identity["package"])
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
