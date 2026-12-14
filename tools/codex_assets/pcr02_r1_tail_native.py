"""Check late R1 callbacks across full-block ARM business transitions, offline only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_pending_native as native, pcr02_r1_weak_repeat as audit
    from .pcr02_r1_stream import development_clips
else:
    import pcr02_pending_native as native
    import pcr02_r1_weak_repeat as audit
    from pcr02_r1_stream import development_clips


# Original dual130 development cohort, not a set of independent speakers.
COHORT = "6b7be45d935af88ed223b5a2bfb0f25d9807c1fb1333fa0315a4f0e0e78d65f1"
BLOCK = 640
LATE = (31, 32, 34, 35, 38, 41, 43, 47, 49, 50, 53, 55, 56, 59, 62, 124, 125, 128)


def aligned(samples):
    return (samples + BLOCK - 1) // BLOCK * BLOCK


def host(exe, pcm):
    _, events = audit.replay(exe, audit.PACK, pcm)
    return [(word, (end-1)//BLOCK) for word, end in events]


def recovery_input(pcm, cut):
    # After the reset start a new stream with 30 silent blocks (also
    # divisible by the 480-sample FSMN step), then an intact control.
    if not 0 < cut < len(pcm)//2 or cut % BLOCK:
        raise ValueError("Expected an interior whole-block cut")
    return pcm[:2*cut] + bytes(60*BLOCK) + pcm


def check(exe, driver, index, word, pcm, modes, control):
    n = len(pcm)//2
    cut = aligned(n)
    extended = pcm + bytes(2*6*BLOCK)
    end = host(exe, extended)
    if host(exe, pcm) or len(end) != 1 or end[0][0] != word:
        raise ValueError(f"Changed late control {index}")
    block = end[0][1]
    prior = [(word, block)] if block < cut//BLOCK else []
    if host(exe, extended[:2*cut]) != prior:
        raise ValueError(f"Unstable prefix {index}")
    resumed = recovery_input(extended, cut)
    suffix = host(exe, resumed[2*cut:])
    if suffix and (len(suffix) != 1 or suffix[0][0] != word or suffix[0][1] < 30):
        raise ValueError(f"Unexpected delayed repeat {index}")
    # Leading silence changes acoustic context even with both clocks aligned.
    # Verify recovery using a separate known positive after the repeat.
    offset = len(resumed) - 2*cut
    resumed += bytes(60*BLOCK + (-offset) % 3840)
    anchor = len(resumed)//1280 - cut//BLOCK
    resumed += control + bytes(12*BLOCK)
    recovery = host(exe, resumed[2*cut:])
    if recovery != suffix + [(word, anchor + {1: 53, 2: 25}[word])]:
        raise ValueError(f"Changed recovery control {index}")
    expected = prior + [(w, cut//BLOCK+b) for w, b in recovery]
    for mode in modes:
        if mode == "continuous":
            native.native(driver, extended, end)
        elif mode == "eof":
            native.native(driver, pcm, [])
        elif mode == "scene":
            native.native(driver, extended, end, "--scene", str(2*cut))
        else:
            native.native(driver, resumed, expected, "--"+mode, str(2*cut))
    return dict(index=index, word=word, samples=n, cut=cut, block=block,
                before_cut=bool(prior), repeat=suffix, resumed=expected, modes=modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "replay", "adapter", "qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+opt, required=True, type=Path)
    parser.add_argument("--mode", action="append", choices=("continuous", "eof", "scene", "pause", "toggle", "restart"))
    parser.add_argument("--index", type=int, choices=LATE, action="append")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    modes = args.mode or ["continuous", "eof", "scene", "pause", "toggle", "restart"]
    subset = args.index or LATE
    if len(set(modes)) != len(modes) or len(set(subset)) != len(subset):
        parser.error("Duplicate modes or controls")
    driver = native.native_command(args.adapter, args.qemu_arm, args.rootfs, args.arm_lib)
    clips = development_clips(args.root)
    cases = {sha256(x).hexdigest(): ("development", k, None, len(x)//2) for k, x in clips}
    if len(cases) != 130 or audit.fit.feed.field.cohort_digest(cases) != COHORT:
        raise ValueError("Changed development cohort")

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.replay, driver[-1], driver[0])]

    report = dict(binaries=hashes(), cohort=COHORT, modes=modes, indices=subset, dry_run=args.dry_run)
    if not args.dry_run:
        rows = [check(args.replay, driver, i, *clips[i], modes, clips[30+clips[i][0]][1])
                for i in subset]
        report.update(rows=rows, words=Counter(r["word"] for r in rows),
                      delivered_before_cut=sum(r["before_cut"] for r in rows))
    if report["binaries"] != hashes():
        raise ValueError("Changed replay, adapter or emulator")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
