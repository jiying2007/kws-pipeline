"""Paired Z or Q host decoder regression on fixed clips and continuous orders."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_tempo_pack import fit, PACK
else:
    from pcr02_r1_tempo_pack import fit, PACK


def targets_for(clips):
    start, targets = 0, []
    for word, audio in clips:
        end = start + len(audio)//2
        if word:
            targets.append((word, start, end))
        start = end
    return targets


def replay(exe, model, pcm):
    _, proc = fit.s.a.run(exe, pcm, "--live-delivery", expected_model=model)
    if fit.s.t.identity(proc) != (model, fit.s.t.PACK):
        raise ValueError("Model or frontend mismatch")
    words, ends = fit.feed.field.observed_delivery(proc, len(pcm)//2, "block")
    return proc, list(zip(words, ends))


def order_jobs(root, offset):
    for i, (_, clips) in enumerate(fit.shuffled_datasets(root, offset + 24)):
        if i >= offset:
            yield i, b"".join(p for _, p in clips), targets_for(clips)


def silence_jobs(root, phases=False):
    if __package__:
        from .pcr02_r1_stream import development_clips
    else:
        from pcr02_r1_stream import development_clips
    clips = development_clips(root)
    for i, (word, pcm) in enumerate(clips):
        if phases:
            for ms in range(30):
                yield (f"K{word}", (i, ms), word), bytes(32*(1200+ms))+pcm+bytes(7680), []
            continue
        for ms in (0, 120, 240, 360, 480, 600, 1200, 2400):
            yield (f"K{word}/{ms}", i, word), bytes(32*ms)+pcm+bytes(7680), []


def context_windows(root):
    probes = {17: (60,), 18: (29, 57), 19: (11,), 30: (46,), 33: (68,), 35: (51,), 44: (37,)}
    for order, (_, clips) in enumerate(fit.shuffled_datasets(root, max(probes) + 1)):
        if order not in probes:
            continue
        targets = targets_for(clips)
        pcm = b"".join(x for _, x in clips)
        for index in probes[order]:
            word, a, b = targets[index]
            left = a // 1920 * 1920 - 96000
            right = min(len(pcm) // 2, b + 32000) // 640 * 640
            if word != 2 or left < 0 or right < b:
                raise ValueError("Invalid K2 probe or truncated target")
            yield order, index, pcm[2*left:2*right], (word, a-left, b-left)


def callback_blocks(events):
    if any(sample <= 0 or sample % 640 for _, sample in events):
        raise ValueError("Expected complete 40 ms delivery blocks")
    return [(word, sample // 640 - 1) for word, sample in events]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    trials = parser.add_mutually_exclusive_group()
    trials.add_argument("--ffmpeg", type=Path, help="Use isolated tempo clips instead of 24 orders")
    trials.add_argument("--next-orders", action="store_true", help="Use orders 24 through 47")
    trials.add_argument("--silence-prefixes", action="store_true",
                        help="Sweep clock-aligned leading silence with a fixed 240 ms tail")
    trials.add_argument("--silence-phases", action="store_true",
                        help="Compare 1200..1229 ms of leading silence with a fixed 240 ms tail")
    trials.add_argument("--adapter", type=Path, help="Check candidate ARM business callbacks on eight K2 windows")
    for key in ("qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--" + key, type=Path)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--z", action="store_true", help="Both programs use the Z model")
    models.add_argument("--z-to-q", action="store_true", help="Check a Z baseline and a Q candidate")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = [args.baseline.resolve(), args.candidate.resolve()]
    runtime = args.qemu_arm, args.rootfs, args.arm_lib
    if args.adapter:
        if not all(runtime):
            parser.error("--adapter requires --qemu-arm, --rootfs and --arm-lib")
        if __package__:
            from . import pcr02_pending_native as native
        else:
            import pcr02_pending_native as native
        driver = native.native_command(args.adapter, *runtime)
        paths.extend((driver[-1], driver[0]))
    elif any(runtime):
        parser.error("ARM paths require --adapter")
    if args.ffmpeg:
        paths.append(args.ffmpeg.resolve())

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]

    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Need distinct programs")
    expected = [fit.s.t.FOLDED if args.z or args.z_to_q else PACK,
                fit.s.t.FOLDED if args.z else PACK]
    result = dict(binaries=initial, models=expected, changes=[], totals={})
    if args.adapter:
        windows = []
        for order, index, pcm, target in context_windows(args.root):
            row = dict(order=order, index=index, samples=len(pcm)//2, pcm=sha256(pcm).hexdigest())
            if not args.dry_run:
                for key, exe, model in zip(("old", "new"), paths[:2], expected):
                    proc, events = replay(exe, model, pcm)
                    score = fit.s.soak.score(proc, len(pcm)//2, [target])
                    row[key] = dict(blocks=callback_blocks(events), matched=score["matched"][1])
                if not row["new"]["matched"]:
                    raise ValueError(f"Missing K2 control {order}/{index}")
                native.native(driver, pcm, row["new"]["blocks"])
            windows.append(row)
        if len(windows) != 8 or hashes() != initial:
            raise ValueError("Incomplete window set or changed binaries")
        print(json.dumps(dict(binaries=initial, models=expected, windows=windows, dry_run=args.dry_run)))
        return
    digest = sha256()
    singles = args.ffmpeg or args.silence_prefixes or args.silence_phases
    if args.silence_prefixes:
        result["prefix_changes"] = []
        controls = {}

    def evaluate(job):
        key, pcm, targets = job
        outputs = []
        if not args.dry_run:
            for exe, model in zip(paths[:2], expected):
                proc, events = replay(exe, model, pcm)
                if singles:
                    outputs.append(events)
                else:
                    outputs.append(fit.s.soak.score(proc, len(pcm)//2, targets))
        return key, sha256(pcm).digest(), outputs

    if args.silence_prefixes or args.silence_phases:
        jobs = silence_jobs(args.root, args.silence_phases)
    elif args.ffmpeg:
        train = [r for r in fit.s.a.corpus(args.root)[0] if r[2][0] in (3, 4)]
        jobs = (((group, key, word), pcm, []) for group, key, word, pcm in
                fit.schedule(args.root, train, paths[2]))
    else:
        jobs = order_jobs(args.root, 24 if args.next_orders else 0)
    with ThreadPoolExecutor(3) as pool:
        for key, signature, outputs in pool.map(evaluate, jobs):
            digest.update(signature)
            group = key[0] if singles else str(key//8)
            row = result["totals"].setdefault(group, Counter())
            row["trials"] += 1
            if not outputs:
                continue
            old, new = outputs
            if singles:
                for side, events in zip(("old", "new"), outputs):
                    ids = [word for word, _ in events]
                    row[side] += int(ids == [key[2]] if key[2] else bool(ids))
                    if args.silence_prefixes:
                        ms = int(group.split("/")[1])
                        relative = [(word, end-16*ms) for word, end in events]
                        if not ms:
                            controls[side, key[1]] = relative
                        elif relative != controls[side, key[1]]:
                            result["prefix_changes"].append([key, side, relative])
                if old != new:
                    result["changes"].append([key, old, new])
            else:
                for side, score in zip(("old", "new"), outputs):
                    row[side+"_K1"] += score["matched"][0]
                    row[side+"_K2"] += score["matched"][1]
                    row[side+"_extras"] += len(score["extras"])
                changes = fit.paired_changes(old, new)
                if any(changes.values()):
                    result["changes"].append([key, changes])
    if initial != hashes():
        raise ValueError("Changed binaries")
    print(json.dumps(dict(result, inputs=digest.hexdigest()), sort_keys=True))


if __name__ == "__main__":
    main()
