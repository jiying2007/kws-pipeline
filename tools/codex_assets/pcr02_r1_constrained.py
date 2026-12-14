"""Noncommercial K1 study using both baseline and false-trigger peaks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_projected as fit
else:
    import pcr02_r1_projected as fit

rows = fit.rows
early = rows.early
PROJECTION_NEG = (
    "03cd4971025384eb50a20c2371bf4afd8b5a5f1a2fb0f622986aecddf32c3879",
    "8d7f864d9c60cce4ffa82ac7391fa2459bc587b922fdce5ece7c38f87f1560d7",
    "e51fbfdcafe1b40f538a011cc0f8d286d8270b8e81a32f83b27f8c4dcd6ef45e",
)
TRANSFER_NEG = (
    "6dd0a360c019c7a5d37c6cfc930ac18321e1e01ca5ff5ad898f8dfabaa5f3561",
    "89e8a098491afda9a7120e7f9018b3ebf997746af159c204b69ca4da818a569f",
    "de87abc0a4f48405f34cebcb838d4614eb5c39db6f1364896ce6f8cf7effc260",
)
TRANSFER_POS = (
    "6c1b98c37a48c827274c588db8ee5502aaa7440052e06b9c30314c874e02bf78",
    "bfffcce3a7a196b77442c3b9ccda4a5e1ce59ee97caa8cd293134d734fa6a2ba",
    "df51e170e2a0e742566ad3b38ae5c50e1faaf352dc284374cccd78188db1940b",
)


def false_peak(study, pcm, restored):
    frames, _ = early.study(study, pcm)
    proc, events, _ = early.study(study, pcm, restored)
    (word, _, end), = early.trace(proc)
    if (word != 1 or [k for k, _ in events] != [1] or
            not 0 <= end < len(frames) or frames[end][0] != 1):
        raise ValueError("Expected one eligible restored false trigger")
    return frames[end][2:] + [1.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "fresh", "projection", "transfer", "projected", "restored"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-replay", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Expected unused private path")
    early.adapt.verified(args.study, rows.STUDY)
    raw = early.adapt.verified(args.root / "r1-input-3656b28/model-int8.r1hq8", early.adapt.MODEL)
    projected = early.adapt.verified(args.projected, rows.PROJECTED)
    restored = early.adapt.verified(args.restored, rows.RESTORED)
    fresh = [fit.read_clip(args.fresh, k) for k in fit.FIT]
    fixed = fresh + [fit.read_clip(args.projection, k) for k in PROJECTION_NEG]
    positives = ([fit.read_clip(args.projection, k) for k in fit.RESTORE_FIT] +
                 [fit.read_clip(args.transfer, k) for k in TRANSFER_POS])
    label, wu = early.clock.pending.development_clips(args.root)[117]
    if label != 0 or sha256(wu).hexdigest() != "57d7bc3b9f975a53ae41ac9b3c39a24ab5f276410992bd503dfbf01af6101108":
        raise ValueError("Unexpected near-word source")
    errors = [fit.read_clip(args.transfer, k) for k in TRANSFER_NEG] + [bytes(290) + wu]
    report = dict(written=False, expected=rows.CONSTRAINED, event_model=rows.identity(rows.CONSTRAINED))
    if not args.dry_run:
        guards = [fit.terminal(args.study, x) for x in fixed]
        guards.extend(false_peak(args.study, x, restored) for x in errors)
        targets = [fit.terminal(args.study, x) for x in positives]
        original = struct.unpack("<141f", early.fit.project(raw, bytes(2256)))
        values = fit.restore(original, struct.unpack("<141f", projected), guards, targets)
        row = struct.pack("<141f", *values)
        if sha256(row).hexdigest() != rows.CONSTRAINED:
            raise ValueError("Constrained row drift")
        wanted = fresh[:1] + positives
        quiet = fixed[1:] + errors + [bytes(19490) + wu]
        for pcm in wanted + quiet:
            events = early.study(args.study, pcm, row)[1]
            if [k for k, _ in events] != ([1] if pcm in wanted else []):
                raise ValueError("Constrained replay regression")
        report.update(positive=len(wanted), negative=len(quiet))
        early.adapt.verified(args.study, rows.STUDY)
        if args.output:
            rows.save(args.output, row, constrained=True)
            report["written"] = True
        else:
            report.update(rows.verify(args.root, early.adapt.corpus(args.root)[0], args.study,
                                      args.verify_replay.resolve(strict=True), row))
            early.adapt.verified(args.study, rows.STUDY)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
