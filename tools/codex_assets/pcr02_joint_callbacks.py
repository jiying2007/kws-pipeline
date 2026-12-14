"""Compare split59 to joint61, or joint61 to guard63, through PCR02 callbacks."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_arm_replay import identity, split_cases
    from .pcr02_native_host import native_command, run_native
    from .pcr02_qivw_pair import parse_replay
    from .pcr02_r1_paths import reviewed
    from .pcr02_r1_stream import development_clips, negative_pairs
    from .pcr02_r1_tempo import transform
    from .pcr02_r1_rhythm import quiet_cut
else:
    from pcr02_arm_replay import identity, split_cases
    from pcr02_native_host import native_command, run_native
    from pcr02_qivw_pair import parse_replay
    from pcr02_r1_paths import reviewed
    from pcr02_r1_stream import development_clips, negative_pairs
    from pcr02_r1_tempo import transform
    from pcr02_r1_rhythm import quiet_cut


# split59 K2 endpoints in the original Euler stream. Some windows overlap.
JOIN_SHA = "a5aec347fede439b566a0b416a04c74fba91b48740de1938945c46f0152bafc3"
REMOVED = (1108080, 4283280, 38760720, 43750320, 45307440, 45560400,
           45706320, 45751440, 49921200, 54410160, 67413840)
RETAINED = (13779120, 13803120, 13828080, 38334000, 40151760, 43325040,
            43354320, 45125040, 45187920, 46555920, 48028560, 54094320)
LOCAL_END = 67440
GUARD_REMOVED = (13779120, 13803120, 40151760, 45125040, 46555920, 48028560)
# Local windows start with a reset. Earlier callbacks need their own expectation.
EARLY = {13803120: (43440, True), 13828080: (42480, True),
         43354320: (38160, False), 46555920: (20880, True)}
RHYTHM_CASES = ((21, 90, 110, (20,)), (69, 90, 110, (0, 10, 20)),
                (53, 80, 125, (0, 10, 20)), (69, 80, 125, (0, 10, 20)),
                (125, 80, 125, (10,)))


def rhythm_probes(root, ffmpeg):
    clips = development_clips(root)
    for i, left, right, offsets in RHYTHM_CASES:
        label, pcm = clips[i]
        if label != 2:
            raise ValueError("Expected K2 tempo control")
        cut = quiet_cut(pcm)
        data = transform(pcm[:cut], left, ffmpeg) + transform(pcm[cut:], right, ffmpeg)
        for ms in offsets:
            yield "rhythm", f"{i}-{left}-{right}-{ms}", bytes(32*ms)+data+bytes(8960)


def check_guard(kind, key, before, after):
    if kind in ("removed", "retained"):
        end = int(key)
        if (end not in REMOVED + RETAINED or (end in REMOVED) != (kind == "removed")):
            raise ValueError("Unknown K2 window")
        old, new = [], []
        if end in EARLY:
            pos, suppress = EARLY[end]
            old.append((2, pos))
            if not suppress:
                new.append((2, pos))
        if end in RETAINED:
            old.append((2, LOCAL_END))
            if end not in GUARD_REMOVED:
                new.append((2, LOCAL_END))
        if before != old or after != new:
            raise ValueError("K2 window discrepancy")
    elif kind == "wu":
        if before or after:
            raise ValueError("Previously rejected K1 triggered")
    else:
        check_change("split" if kind == "rhythm" else kind, before, after)


def probes(root, ffmpeg):
    for i, ms, data in split_cases(development_clips(root)):
        yield "split", f"{i}-{ms}", data
    items = {(name, i): (word, pcm) for name, i, word, pcm, _ in reviewed(root)}
    for i, offsets in ((1, (13, 14)), (5, (9, 10, 11))):
        label, pcm = items["near-words", i]
        if label:
            raise ValueError("Expected negative near-word")
        for ms in offsets:
            yield "wu" if i == 5 else "residual", f"{i}-{ms}", bytes(32*(600+ms))+pcm+bytes(8000)
    label, pcm = items["train", 8]
    if label != 1:
        raise ValueError("Expected K1 control")
    yield "slow", "8-90-10", bytes(320)+transform(pcm, 90, ffmpeg)+bytes(8960)
    _, clips = next(negative_pairs(root))
    stream = b"".join(pcm for _, pcm in clips)
    if hashlib.sha256(stream).hexdigest() != JOIN_SHA:
        raise ValueError("Negative stream changed")
    for end in sorted(REMOVED + RETAINED):
        data = stream[2*(end-LOCAL_END):2*(end+16000)]
        yield "removed" if end in REMOVED else "retained", str(end), data


def check_change(kind, before, after):
    if kind in ("removed", "retained"):
        target = (2, LOCAL_END)
        if before.count(target) != 1:
            raise ValueError("Expected one baseline target endpoint")
        expected = [x for x in before if x != target] if kind == "removed" else before
    else:
        word = {"split": 2, "slow": 1, "wu": 1, "residual": 1}[kind]
        if [w for w, end in before] != [word]:
            raise ValueError("Missing positive baseline response")
        expected = [] if kind == "wu" else before
    if after != expected:
        raise ValueError("Unexpected decoder change")


def events(result, pcm):
    ids = parse_replay(result, pcm)
    return [(word, json.loads(line)["end_sample"])
            for word, line in zip(ids, result.stdout.splitlines())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "replay", "native", "ffmpeg"):
        parser.add_argument("--"+name, required=True, type=Path)
    for name in ("qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--guard63", action="store_true",
                        help="Compare joint61 to guard63 and include asymmetric tempo controls")
    parser.add_argument("--baseline-native", type=Path,
                        help="Also verify baseline callbacks under the same runtime")
    args = parser.parse_args()
    cmd = native_command(args.native, args.qemu_arm, args.rootfs, args.arm_lib)
    programs = [p.resolve(strict=True) for p in (args.baseline, args.replay, args.native, args.ffmpeg)]
    if args.baseline_native:
        previous = native_command(args.baseline_native, args.qemu_arm, args.rootfs, args.arm_lib)
        programs.append(args.baseline_native.resolve(strict=True))

    def fingerprints():
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in programs]

    hashes = fingerprints()
    if hashes[0] == hashes[1]:
        parser.error("Expected distinct decoders")
    if args.baseline_native and hashes[2] == hashes[4]:
        parser.error("Expected distinct business drivers")
    counts = Counter()
    digest = hashlib.sha256()
    callbacks = 0
    baseline_callbacks = 0
    def cases():
        if args.guard63:
            yield from rhythm_probes(args.root, programs[3])
        yield from probes(args.root, programs[3])

    for kind, key, pcm in cases():
        counts[kind] += 1
        digest.update(hashlib.sha256(pcm).digest())
        if args.dry_run:
            continue
        before, after = [subprocess.run([p], input=pcm, capture_output=True, check=True,
                                        timeout=60) for p in programs[:2]]
        try:
            if identity(before) != identity(after):
                raise ValueError("Model or pack mismatch")
            rows = events(after, pcm)
            old = events(before, pcm)
            if args.guard63:
                check_guard(kind, key, old, rows)
            else:
                check_change(kind, old, rows)
            if args.baseline_native:
                if run_native(previous, pcm, control=before) != [word for word, end in old]:
                    raise ValueError("Baseline business event mismatch")
                baseline_callbacks += len(old)
            if run_native(cmd, pcm, control=after) != [word for word, end in rows]:
                raise ValueError("Business event mismatch")
            callbacks += len(rows)
        except ValueError as exc:
            raise ValueError(f"{kind} {key}: {exc}") from exc
    expected = dict(split=13, slow=1, wu=3, residual=2, removed=11, retained=12)
    if args.guard63:
        expected["rhythm"] = 11
    if counts != expected:
        raise ValueError("Incomplete probe set")
    if hashes != fingerprints():
        raise ValueError("Program changed during evaluation")
    print(json.dumps(dict(probes=counts, callbacks=None if args.dry_run else callbacks,
                          baseline_callbacks=baseline_callbacks if args.baseline_native and not args.dry_run else None,
                          hashes=hashes, pcm_digest=digest.hexdigest(), inference=not args.dry_run)))


if __name__ == "__main__":
    main()
