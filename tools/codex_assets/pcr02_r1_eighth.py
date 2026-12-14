"""Derive the private noncommercial K1 WO row with one eighth of C's residual."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_protected_row as rows
else:
    import pcr02_r1_protected_row as rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "protected"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-replay", type=Path)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if bool(args.study) != bool(args.verify_replay):
        parser.error("Pair --study with --verify-replay")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Expected unused private output path")
    early = rows.early
    raw = early.adapt.verified(args.root / "r1-input-3656b28/model-int8.r1hq8", early.adapt.MODEL)
    protected = early.adapt.verified(args.protected, rows.ROW)
    row = rows.interpolate(early.fit.project(raw, bytes(2256)), protected)
    if sha256(row).hexdigest() != rows.EIGHTH:
        raise ValueError("Unexpected interpolated WO")
    report = dict(row=rows.EIGHTH, event_model=rows.identity(rows.EIGHTH), written=False)
    if args.study:
        early.adapt.verified(args.study, rows.STUDY)
        binary = args.verify_replay.resolve(strict=True)
        if not args.dry_run:
            report.update(rows.verify(args.root, early.adapt.corpus(args.root)[0], args.study, binary, row))
            early.adapt.verified(args.study, rows.STUDY)
    elif not args.dry_run:
        rows.save(args.output, row, eighth=True)
        report["written"] = True
    print(json.dumps(report))


if __name__ == "__main__":
    main()
