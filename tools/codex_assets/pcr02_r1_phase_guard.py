"""Private research fit preserving two F gains and restoring two N frames plus one near word."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_transfer_phase as phase
    from . import pcr02_r1_projected as projection
else:
    import pcr02_r1_transfer_phase as phase
    import pcr02_r1_projected as projection

rows = projection.rows
early = rows.early


def peaks(study, row, pcm, count):
    frames, _ = early.study(study, pcm)
    proc, events, _ = early.study(study, pcm, row)
    (word, _, end), = early.trace(proc)
    if (word != 1 or [k for k, _ in events] != [1] or
            not 1 <= count <= end+1 <= len(frames)):
        raise ValueError("Unexpected K1 terminal interval")
    selected = frames[end+1-count:end+1]
    if any(v[0] != 1 or len(v) != 142 for v in selected):
        raise ValueError("Ineligible K1 terminal frame")
    return [v[2:] + [1.] for v in selected]


def train(study, base, fitted, clips, near):
    guards = [peaks(study, fitted, clips[i], 1)[0] for i in (3, 4)]
    targets = peaks(study, base, clips[2], 2)
    targets.extend(peaks(study, fitted, bytes(2*358) + near + bytes(16000), 1))
    values = projection.restore(struct.unpack("<141f", base), struct.unpack("<141f", fitted),
                                guards, targets)
    row = struct.pack("<141f", *values)
    if sha256(row).hexdigest() != rows.PHASE_GUARD:
        raise ValueError("Protected phase fit changed")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "transfer", "constrained", "phase-fit"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-replay", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Expected unused private output path")
    early.adapt.verified(args.study, rows.STUDY)
    base = early.adapt.verified(args.constrained, rows.CONSTRAINED)
    fitted = early.adapt.verified(args.phase_fit, rows.PHASE_FIT)
    clips = [projection.read_clip(args.transfer, key) for key in phase.KEYS]
    near = phase.near_word(args.root)
    report = dict(row=rows.PHASE_GUARD, event_model=rows.identity(rows.PHASE_GUARD), written=False)
    if not args.dry_run:
        row = train(args.study, base, fitted, clips, near)
        controls = clips + [bytes((j+b)*2)+near+bytes(16000)
                            for j in range(355, 361) for b in (0, 9600)]
        for i, pcm in enumerate(controls):
            events = early.study(args.study, pcm, row)[1]
            if [k for k, _ in events] != ([1] if i < len(phase.stream.KEYS) else []):
                raise ValueError("Unexpected guard replay")
        report.update(controls=len(controls))
        if args.verify_replay:
            report.update(rows.verify(args.root, early.adapt.corpus(args.root)[0], args.study,
                                      args.verify_replay.resolve(strict=True), row))
        early.adapt.verified(args.study, rows.STUDY)
        if args.output:
            rows.save_verified(args.output, row, rows.PHASE_GUARD)
            report.update(written=True)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
