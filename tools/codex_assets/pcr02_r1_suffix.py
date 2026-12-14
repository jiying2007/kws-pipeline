"""Measure reuse of a rejected K2 suffix across an artificial audio join."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_joint_callbacks import GUARD_REMOVED, LOCAL_END, JOIN_SHA, identity
    from .pcr02_r1_stream import development_clips, negative_pairs
    from .pcr02_r1_tail import parse_delivery
    from .pcr02_native_host import native_command, run_native
else:
    from pcr02_joint_callbacks import GUARD_REMOVED, LOCAL_END, JOIN_SHA, identity
    from pcr02_r1_stream import development_clips, negative_pairs
    from pcr02_r1_tail import parse_delivery
    from pcr02_native_host import native_command, run_native


def outcome(rows, label, cut, stop):
    if not rows:
        return "miss" if label else "clear"
    if len(rows) != 1:
        return "multiple"
    word, first, last, callback = rows[0]
    if not 0 < first <= last <= callback:
        raise ValueError("Invalid dependency or delivery")
    if last <= cut:
        return "prefix"
    if first <= cut:
        return "cross"
    if not label:
        return "negative"
    if word != label:
        return "wrong"
    return "local" if first <= stop else "tail"


def cases(root, short):
    clips = development_clips(root)
    if clips[32][0] != 2 or Counter(w for w, _ in clips) != {0: 60, 1: 35, 2: 35}:
        raise ValueError("Unexpected corpus")
    _, stream = next(negative_pairs(root))
    data = b"".join(p for _, p in stream)
    if sha256(data).hexdigest() != JOIN_SHA:
        raise ValueError("Unexpected negative stream")
    for end in GUARD_REMOVED:
        for offset in (0, 160, 320):
            prefix = data[2*(end-LOCAL_END):2*(end+offset)]
            for i, (word, audio) in enumerate(clips):
                if not short or i == 32:
                    yield end, offset, i, word, prefix, audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("baseline-native", "native", "qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--short", action="store_true", help="Only K2 clip 32")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    native = []
    if args.native or args.baseline_native or args.qemu_arm or args.rootfs or args.arm_lib:
        if not (args.native and args.baseline_native):
            parser.error("Supply both business drivers")
        native = [native_command(path, args.qemu_arm, args.rootfs, args.arm_lib)
                  for path in (args.baseline_native, args.native)]
    programs = [p.resolve(strict=True) for p in (args.baseline, args.candidate)]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs + [c[-1] for c in native]]
    initial = hashes()
    if len(set(initial)) != len(initial):
        parser.error("Use distinct baseline and candidate programs")

    def probe(case):
        end, offset, index, word, prefix, audio = case
        cut = len(prefix)//2
        pcm = prefix + audio + bytes(8960)
        result = [subprocess.run([p, "--delivery"], input=pcm, capture_output=True,
                                 timeout=90, check=True) for p in programs]
        if identity(result[0]) != identity(result[1]):
            raise ValueError("Model or pack mismatch")
        pair = [parse_delivery(r, pcm) for r in result]
        for driver, ref, rows in zip(native, result, pair):
            if run_native(driver, pcm, control=ref) != [row[0] for row in rows]:
                raise ValueError(f"Driver mismatch at {end}/{offset}/{index}")
        stop = cut + len(audio)//2
        labels = [outcome(rows, word, cut, stop) for rows in pair]
        silence = None
        if labels[0] == "cross" and not pair[1]:
            # Same length and model phase, without the preceding speech.
            control = bytes(len(prefix)) + pcm[len(prefix):]
            run = subprocess.run([programs[1], "--delivery"], input=control, capture_output=True,
                                 timeout=90, check=True)
            silence = outcome(parse_delivery(run, control), word, cut, stop)
        return word, labels, pair, cut, silence

    jobs = list(cases(args.root, args.short))
    if len(jobs) != (18 if args.short else 2340):
        raise ValueError("Incomplete probe matrix")
    counts = [Counter() for _ in range(3)]
    detail = []
    dropped = []
    if not args.dry_run:
        with ThreadPoolExecutor(1 if native else 3) as pool:
            for case, (word, labels, pair, cut, silence) in zip(jobs, pool.map(probe, jobs)):
                counts[word]["->".join(labels)] += 1
                if silence is not None:
                    dropped.append(dict(end=case[0], offset=case[1], index=case[2],
                                        word=word, silent_prefix=silence))
                if args.short:
                    detail.append([*case[:3], [[[w, f-cut, l-cut, d-cut] for w, f, l, d in rows]
                                               for rows in pair]])
    if hashes() != initial:
        raise ValueError("Program changed")
    print(json.dumps(dict(trials=len(jobs), hashes=initial, inference=not args.dry_run,
                          transitions=counts, short_offsets=detail, dropped=dropped)))


if __name__ == "__main__":
    main()
