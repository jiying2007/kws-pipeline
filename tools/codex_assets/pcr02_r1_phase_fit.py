"""Noncommercial phase-augmented terminal-row fit and paired development checks."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_transfer_phase as phase
else:
    import pcr02_r1_transfer_phase as phase

early = phase.early
EXPECTED = phase.fit.rows.PHASE_FIT


def example(study, row, pcm, positive):
    proc, events, _ = early.study(study, pcm, row)
    trace = early.trace(proc)
    if not events and not trace:
        return None
    frames, _ = early.study(study, pcm)
    (word, _, end), = trace
    if (word != 1 or [k for k, _ in events] != [1] or
            not 0 <= end < len(frames) or frames[end][0] != 1):
        raise ValueError("Unexpected terminal peak")
    return frames[end][2:] + [1.], .3 if positive else -1.


def train(base, examples):
    import numpy as np
    vectors, labels = zip(*(pair for pair in examples if pair is not None))
    x = np.asarray(vectors, dtype=np.float64)
    if (x.shape != (len(labels), 141) or not np.isfinite(x).all()
            or set(labels) != {.3, -1.}):
        raise ValueError("Need finite positive and negative terminal peaks")
    # Solve in the dual since fewer than 141 peak observations are available.
    delta = x.T @ np.linalg.solve(x @ x.T + 100*np.eye(len(x)), labels)
    values = np.asarray(struct.unpack("<141f", base)) + delta
    if not np.isfinite(values).all():
        raise ValueError("Invalid classifier")
    return struct.pack("<141f", *values), Counter(labels)


def outcomes(study, pair, job):
    label, pcm = job
    decisions = []
    for row in pair:
        _, events, _ = early.study(study, pcm, row)
        if [k for k, _ in events] not in ([], [1]):
            raise ValueError("Unexpected event sequence")
        decisions.append(int(bool(events)))
    return f"{label}/{decisions[0]}/{decisions[1]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "transfer", "constrained"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--rooms", type=Path, help="Optional development room pack distinct from fitting PCM")
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Unused private path for the fitted row")
    mode.add_argument("--verify-replay", type=Path, help="Verify compiled events and bounds against study")
    parser.add_argument("--root", type=Path, help="Development corpus root for --verify-replay")
    args = parser.parse_args()
    if bool(args.root) != bool(args.verify_replay):
        parser.error("--root and --verify-replay must be used together")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Expected unused output path")
    early.adapt.verified(args.study, phase.fit.rows.STUDY)
    base = early.adapt.verified(args.constrained, phase.fit.rows.CONSTRAINED)
    clips = [phase.fit.fit.read_clip(args.transfer, key) for key in phase.KEYS]
    positives = len(phase.stream.KEYS)
    jobs = {"fit_offsets": [], "intermediate_offsets": []}
    for index, pcm in enumerate(clips):
        for offset in range(0, 480, 20):
            group = "intermediate_offsets" if offset % 40 else "fit_offsets"
            jobs[group].append((int(index < positives), bytes(2*offset)+pcm))
    if args.rooms:
        jobs["rooms"] = [(k, pcm) for pos in (False, True)
                         for _, _, k, pcm in early.cases(None, [], args.rooms, pos)]
        known = {pcm for group in ("fit_offsets", "intermediate_offsets") for _, pcm in jobs[group]}
        if not jobs["rooms"] or any(pcm in known for _, pcm in jobs["rooms"]):
            raise ValueError("Empty or overlapping room group")
    report = dict(planned={k: len(v) for k, v in jobs.items()}, dry_run=args.dry_run)
    if not args.dry_run:
        with ThreadPoolExecutor(4) as pool:
            samples = list(pool.map(lambda j: example(args.study, base, j[1], j[0]), jobs["fit_offsets"]))
            row, counts = train(base, samples)
            digest = sha256(row).hexdigest()
            if digest != EXPECTED:
                raise ValueError("Phase fit changed")
            report.update(row=digest, peaks=counts)
            for name, group in jobs.items():
                report[name] = Counter(pool.map(lambda j: outcomes(args.study, (base, row), j), group))
        early.adapt.verified(args.study, phase.fit.rows.STUDY)
        if args.output:
            phase.fit.rows.save(args.output, row, phase_fit=True)
            report.update(written=True, event_model=phase.fit.rows.identity(digest))
        if args.verify_replay:
            report.update(phase.fit.rows.verify(args.root, early.adapt.corpus(args.root)[0],
                                                args.study, args.verify_replay.resolve(strict=True), row))
            early.adapt.verified(args.study, phase.fit.rows.STUDY)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
