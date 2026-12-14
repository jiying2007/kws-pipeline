"""Prepare local noncommercial development WAV inputs for independent v2/v3 replay."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import wave

if __package__:
    from . import pcr02_field_pair as field
    from .pcr02_r1_stream import development_clips
    from .pcr02_r1_matched_rooms import a, seeds, sources
else:
    import pcr02_field_pair as field
    from pcr02_r1_stream import development_clips
    from pcr02_r1_matched_rooms import a, seeds, sources


def depth_seeds(previous):
    rooms = [int.from_bytes(sha256(b"depth-151" + bytes([i])).digest()[:4], "big")
             for i in range(6)]
    if len(set(rooms)) != len(rooms) or set(rooms).intersection(previous):
        raise ValueError("Repeated depth room")
    return rooms


def projection_seeds(previous):
    rooms = [int.from_bytes(sha256(b"projection-161" + bytes([i])).digest()[:4], "big")
             for i in range(12)]
    if len(set(rooms)) != len(rooms) or set(rooms).intersection(previous):
        raise ValueError("Repeated projection room")
    return rooms


def transfer_seeds(previous):
    used = set(previous)
    used.update(depth_seeds(previous))
    used.update(projection_seeds(used))
    rooms = [int.from_bytes(sha256(b"transfer-162" + bytes([i])).digest()[:4], "big")
             for i in range(24)]
    if len(set(rooms)) != len(rooms) or used.intersection(rooms):
        raise ValueError("Repeated transfer room")
    return rooms


def constraint_seeds(previous):
    used = set(previous)
    used.update(transfer_seeds(previous))
    used.update(depth_seeds(previous))
    used.update(projection_seeds(previous))
    rooms = [int.from_bytes(sha256(b"constraints-163" + bytes([i])).digest()[:4], "big")
             for i in range(12)]
    if len(set(rooms)) != len(rooms) or used.intersection(rooms):
        raise ValueError("Repeated constraint room")
    return rooms


def guard_seeds(previous):
    used = set(previous)
    for generate in (depth_seeds, projection_seeds, transfer_seeds, constraint_seeds):
        used.update(generate(previous))
    rooms = [int.from_bytes(sha256(b"guard-166" + bytes([i])).digest()[:4], "big")
             for i in range(18)]
    if len(set(rooms)) != len(rooms) or used.intersection(rooms):
        raise ValueError("Repeated guard room")
    return rooms


def render(job):
    seed, label, pcm = job
    views = a.render(pcm, seed)
    return label, [a.padded(views[key], ms)
                   for key in ("room", "room_motor") for ms in range(0, 30, 5)]


def joined(clips, gap_ms):
    data, targets = bytearray(), []
    for label, pcm in clips:
        start = len(data) // 2
        data.extend(pcm)
        if label:
            targets.append([label, start, len(data) // 2])
        data.extend(bytes(32 * gap_ms))
    return targets, [bytes(data)]


def package(dest, batches, expected, *, feed_only=False, dual=False, mixed=False):
    # Never append to an existing run. Write the local manifest only after readback.
    dest.mkdir(mode=0o700)
    audio = dest / "audio"
    audio.mkdir(mode=0o700)
    rows = {}
    for label, inputs in batches:
        for pcm in inputs:
            key = sha256(pcm).hexdigest()
            if key in rows or not pcm or len(pcm) % 2:
                raise ValueError("Invalid or duplicate development input")
            if mixed:
                if not feed_only:
                    raise ValueError("Mixed inputs require feed-only")
                field.stream_targets(label, len(pcm) // 2)
            elif type(label) is not int or label not in ((0, 1, 2) if dual else (0, 1)):
                raise ValueError("Invalid development label")
            name = key+".wav"
            with (audio / name).open("xb") as out, wave.open(out, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            rows[key] = (dict(kind="development_stream", targets=label, wav=name, pcm_sha256=key)
                         if mixed else dict(kind="development", label=label, wav=name, pcm_sha256=key))
    if len(rows) != expected:
        raise ValueError("Incomplete room pack")
    lines = [json.dumps(rows[k], sort_keys=True)+"\n" for k in sorted(rows)]
    cases = field.inputs(audio, lines, mixed=mixed)
    plan = [json.dumps(field.delivery_identity(key, cases[key][3], feed_only), sort_keys=True)+"\n"
            for key in sorted(cases)]
    with (dest / "plan.jsonl").open("x", encoding="utf-8") as out:
        out.writelines(plan)
    with (dest / "manifest.jsonl").open("x", encoding="utf-8") as out:
        out.writelines(lines)
    return dict(files=len(cases), samples=sum(row[3] for row in cases.values()),
                cohort_sha256=field.cohort_digest(cases),
                plan_sha256=sha256((dest / "plan.jsonl").read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New private directory")
    parser.add_argument("--subset", choices=("anchor", "fresh", "depth", "projection", "transfer", "constraints", "guard", "dual130"), required=True,
                        help="dual130 uses unrendered two-word development clips, unpadded by default")
    parser.add_argument("--feed-only", action="store_true", help="Generate a v3 plan without end flush")
    parser.add_argument("--join-ms", type=int, choices=(0, 300),
                        help="Join dual130 as one v3 stream, with this silence after each clip")
    parser.add_argument("--tail-ms", type=int, choices=(0, 240, 1000), default=0,
                        help="Append silence to dual130 development WAVs before hashing (separate diagnostic cohort)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.join_ms is not None and (args.subset != "dual130" or not args.feed_only or args.tail_ms):
        parser.error("--join-ms requires dual130 --feed-only without tail padding")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose an unused path inside an existing directory")
    if args.tail_ms and args.subset != "dual130":
        parser.error("--tail-ms applies only to dual130")
    report = dict(dry_run=args.dry_run, subset=args.subset, tail_ms=args.tail_ms,
                  protocol=field.delivery_protocol(args.feed_only))
    if args.subset == "dual130":
        clips = development_clips(args.root)
        if (Counter(k for k, _ in clips) != {0: 60, 1: 35, 2: 35} or
                len({pcm for _, pcm in clips}) != 130):
            raise ValueError("Expected 130 unique dual-word development clips")
        if args.join_ms is not None:
            report.update(planned=1, join_ms=args.join_ms)
            if not args.dry_run:
                report.update(package(args.output, [joined(clips, args.join_ms)], 1,
                                      feed_only=True, mixed=True))
        else:
            report["planned"] = len(clips)
        if not args.dry_run and args.join_ms is None:
            suffix = bytes(32*args.tail_ms)
            report.update(package(args.output, ((k, [pcm+suffix]) for k, pcm in clips), len(clips),
                                  feed_only=args.feed_only, dual=True))
    else:
        cases, _ = sources(args.root)
        rooms = seeds(cases)
        selected = rooms[:2] if args.subset == "anchor" else rooms[2:]
        if args.subset == "depth":
            selected = depth_seeds(rooms)
        if args.subset == "projection":
            selected = projection_seeds(rooms + depth_seeds(rooms))
        if args.subset == "transfer":
            selected = transfer_seeds(rooms)
        if args.subset == "constraints":
            selected = constraint_seeds(rooms)
        if args.subset == "guard":
            selected = guard_seeds(rooms)
        jobs = [(s, cases[i][1], cases[i][2]) for s in selected for i in sorted(cases)]
        report["planned"] = 12*len(jobs)
        if not args.dry_run:
            with ProcessPoolExecutor(4) as pool:
                report.update(package(args.output, pool.map(render, jobs), report["planned"],
                                      feed_only=args.feed_only))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
