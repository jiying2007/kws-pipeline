"""Noncommercial K1 WO study: restore one positive logit while preserving three near words."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import wave

if __package__:
    from . import pcr02_r1_protected_row as rows
else:
    import pcr02_r1_protected_row as rows


# The four fresh92 clips are fitting inputs, never held-out evaluations.
FIT = (
    "93c6d34698a61a096f68c1ba85db65310ed9ef8351c483ba18617332babc4918",
    "47f46667176ae7045856d4c2258d95baf45c44dd5d04c8310479689d733803f3",
    "7b99da213707feaa619010e747f35aefb24f1824cadf6d72e2b1621d1e11531d",
    "9da58060380eae87a41ba1abc3b0b7430fa2cdefff45dd983ada25fcec737833",
)


RESTORE_FIT = (
    "8cb9d4f61e9ba7dc851f18827a390449af3fc26c8a1ffc000ef66ebf92b0020f",
    "d5e02610e24d2956b40eb122e838b668212b788a97cf3c0c0c53bb9fc1e03200",
    "f35d5f0822dd0f93e685b3044585c6edbb41348b67b1fb29430c9e249edb1302",
)


def dot(u, v):
    return sum(x*y for x, y in zip(u, v))


def project(original, current, target, guards):
    """Minimum norm correction orthogonal to all guard vectors, including bias."""
    vectors = [original, current, target, *guards]
    if not target or any(len(v) != len(target) or not all(map(math.isfinite, v)) for v in vectors):
        raise ValueError("Invalid projection dimensions or values")
    basis = []
    for vector in [*guards, target]:
        for prev in basis:
            scale = dot(vector, prev) / dot(prev, prev)
            vector = [x - scale*y for x, y in zip(vector, prev)]
        if dot(vector, vector) <= 1e-12:
            raise ValueError("Dependent projection constraints")
        basis.append(vector)
    direction = basis[-1]
    scale = (dot(original, target) - dot(current, target)) / dot(direction, target)
    result = [x + scale*y for x, y in zip(current, direction)]
    if not all(map(math.isfinite, result)):
        raise ValueError("Invalid projection")
    return result


def restore(reference, current, guards, targets):
    """Keep all prior logits fixed while restoring successive reference peaks."""
    fixed = list(guards)
    for target in targets:
        current = project(reference, current, target, fixed)
        fixed.append(target)
    return current


def read_clip(directory, key):
    with wave.open(str(directory / "audio" / (key + ".wav")), "rb") as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected mono PCM16 at 16 kHz")
        pcm = f.readframes(f.getnframes())
    if sha256(pcm).hexdigest() != key:
        raise ValueError("Unexpected fitting clip")
    return pcm


def terminal(study, pcm):
    values, bounds = rows.early.study(study, pcm)
    (_, _, end), = bounds
    if bounds[0][0] != 1 or not 0 <= end < len(values) or values[end][0] != 1:
        raise ValueError("Expected an eligible K1 terminal peak")
    return values[end][2:] + [1.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "fresh", "eighth"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-replay", type=Path)
    parser.add_argument("--restore-from", type=Path, help="Fit three additional positives from projection rooms")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Expected unused private output path")
    early = rows.early
    early.adapt.verified(args.study, rows.STUDY)
    raw = early.adapt.verified(args.root / "r1-input-3656b28/model-int8.r1hq8", early.adapt.MODEL)
    reference = early.fit.project(raw, bytes(2256))
    base = early.adapt.verified(args.eighth, rows.EIGHTH)
    clips = [read_clip(args.fresh, key) for key in FIT]
    if args.restore_from:
        clips.extend(read_clip(args.restore_from, key) for key in RESTORE_FIT)
    expected = rows.RESTORED if args.restore_from else rows.PROJECTED
    report = dict(row=expected, event_model=rows.identity(expected), written=False)
    if args.verify_replay:
        binary = args.verify_replay.resolve(strict=True)
    if not args.dry_run:
        vectors = [terminal(args.study, pcm) for pcm in clips]
        original = struct.unpack("<141f", reference)
        values = project(original, struct.unpack("<141f", base), vectors[0], vectors[1:len(FIT)])
        row = struct.pack("<141f", *values)
        if sha256(row).hexdigest() != rows.PROJECTED:
            raise ValueError("Projected row drift")
        if args.restore_from:
            values = restore(original, struct.unpack("<141f", row), vectors[:len(FIT)], vectors[len(FIT):])
            row = struct.pack("<141f", *values)
            if sha256(row).hexdigest() != expected:
                raise ValueError("Restored row drift")
        for index, pcm in enumerate(clips):
            events = early.study(args.study, pcm, row)[1]
            if [word for word, _ in events] != ([] if 0 < index < len(FIT) else [1]):
                raise ValueError("Fitting regression")
        early.adapt.verified(args.study, rows.STUDY)
        if args.output:
            rows.save(args.output, row, projected=expected == rows.PROJECTED, restored=expected == rows.RESTORED)
            report["written"] = True
        else:
            report.update(rows.verify(args.root, early.adapt.corpus(args.root)[0], args.study, binary, row))
            early.adapt.verified(args.study, rows.STUDY)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
