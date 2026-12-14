"""Reproduce the noncommercial room-protected WO package in a private directory."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_suffix_fit as fit
else:
    import pcr02_r1_suffix_fit as fit

early = fit.study.early
fold = early.pack.fold
ROW = "2b58109a8582c2fcfe81557e246c99b7d3dbd2930750f8e642b82ffb73e24dfc"
SOURCE = "c05f5d8d538579d5d614f4a504f7709b5be99e7d6fa23a55197a52eb67cf760e"
PACK = "7d19727f8d7302170915650cb9cf8f4287775ad926ca56f1c83604a5924d209a"


def materialize(base, model, row):
    if [sha256(b).hexdigest() for b in (base, model, row)] != [fold.BASE, early.pack.PACK, ROW]:
        raise ValueError("Unexpected source, tempo package or fitted row")
    fp, output = bytearray(base), bytearray(model)
    for i in (1462, 2093):
        start, bias = 4*(390474+i*140), 4*(754614+i)
        exact = len(output)-560*(5-fold.a.KEEP.index(i))
        packed_bias = len(output)-2800-2601*4+4*i
        fp[start:start+560] = output[exact:exact+560]
        fp[bias:bias+4] = output[packed_bias:packed_bias+4]
    if sha256(fp).hexdigest() != early.pack.SOURCE or output[24:88] != early.pack.SOURCE.encode():
        raise ValueError("Unexpected tempo source")
    original = early.fit.project(model, bytes(2256))
    delta = [x-y for x, y in zip(struct.unpack("<141f", row), struct.unpack("<141f", original))]
    fold.merge_row(fp, output, 2093, delta)
    output[24:88] = sha256(fp).hexdigest().encode()
    if output[24:88] != SOURCE.encode() or sha256(output).hexdigest() != PACK:
        raise ValueError("Unexpected fitted model")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "pack", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--protect-rooms", type=Path, nargs=2, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        parser.error("Expected unused private output path")
    early.adapt.verified(args.study, fit.DUAL)
    base = early.adapt.verified(args.root/"r1-input-3656b28/model.f32le", fold.BASE)
    model = early.adapt.verified(args.pack, early.pack.PACK)
    protect = [fit.read_clip(folder, key) for folder, keys in zip(args.protect_rooms, fit.ROOM_LOSSES)
               for key in keys]
    if not args.dry_run:
        jobs = [job for job in fit.study.cases(args.root, "speech") if job[2] == 2]
        jobs.extend(fit.study.cases(args.root, "erased"))
        delta = fit.training(args.study, jobs, protect)
        initial = early.fit.project(model, bytes(2256))
        row = struct.pack("<141f", *(x+y for x, y in zip(struct.unpack("<141f", initial), [*delta, 0.])))
        output = materialize(base, model, row)
        early.adapt.verified(args.study, fit.DUAL)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as target:
            target.write(output)
        early.adapt.verified(args.output, PACK)
    print(json.dumps(dict(expected=PACK, source=SOURCE, row=ROW, written=not args.dry_run)))


if __name__ == "__main__":
    main()
