"""Isolated ARM business callbacks during bounded K1 decisions. Run serially."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_delay import bounds, hits
else:
    from pcr02_r1_delay import bounds, hits

if __package__:
    from .pcr02_native_host import native_command, check_events
    from .pcr02_r1_delay import controls, development_clips, load, observed_delivery, FOLDED, PACK, identity
else:
    from pcr02_native_host import native_command, check_events
    from pcr02_r1_delay import controls, development_clips, load, observed_delivery, FOLDED, PACK, identity


def cases(root):
    groups, pcm = load(root / "himia-hardneg-20260928")
    probes = [(k, x) for k, x in development_clips(root) if k]
    data, targets = controls(groups, pcm, probes, True)
    if sha256(data).hexdigest() != "2091e743af17fc923247d7b45aa30e95dfdaf218a79491872871f13511763374":
        raise ValueError("Changed control stream")
    # First WO dependency ends from the ordinary trace, one genuine K1 and
    # one K1 on a K2 window are included alongside the five switches.
    for i, end in ((115, 4168560), (189, 6888240), (231, 8512560), (602, 22254480),
                   (609, 22590480), (889, 33092880), (1029, 38404560)):
        start = targets[i-1][1]
        origin = start // 1920 * 1920
        stop = targets[i+1][1]
        audio = bytes(2*(start-origin)) + data[2*start:2*stop]
        cut = 2*((end+639)//640*640-origin)
        word, first, last = targets[i]
        yield i, audio, cut, (word, first-origin, last-origin)


def delivery(exe, pcm):
    result = subprocess.run([exe, "--delivery"], input=pcm, capture_output=True,
                            check=True, timeout=60)
    words, submitted = observed_delivery(result, len(pcm)//2)
    if identity(result) != (FOLDED, PACK):
        raise ValueError("Unexpected replay identity")
    return result, [(w, (s-1)//640) for w, s in zip(words, submitted)]


def direct(exe, pcm):
    return delivery(exe, pcm)[1]


def phases(pcm, target, programs, drivers):
    """Sweep 10 ms offsets over the common 120 ms period of both clocks."""
    rows = []
    for shift in range(0, 1920, 160):
        audio = bytes(2*shift) + pcm
        row = dict(shift=shift)
        for key, exe, driver in zip(("before", "after"), programs, drivers):
            proc, events = delivery(exe, audio)
            peaks = [(w, first-shift, end-shift)
                     for w, first, end in bounds(proc, [w for w, _ in events])]
            native(driver, audio, events)
            row[key] = dict(hit=bool(hits(peaks, [target])), events=events,
                            peaks=[p for p in peaks if p[1] > target[1]])
        rows.append(row)
    return rows


def verify(result, size, expected):
    words = check_events(result, size)
    blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
              if line.startswith(b"hit_block=")]
    if len(words) != len(blocks) or list(zip(words, blocks)) != expected:
        raise ValueError(f"Expected {expected}, got {words} at {blocks}")


def native(cmd, pcm, expected, *options):
    result = subprocess.run([*cmd, *options], input=pcm, capture_output=True,
                            check=True, timeout=90+len(pcm)/32000)
    verify(result, len(pcm), expected)


def check(i, pcm, cut, programs, drivers, transitions, *, strict=False, late=False):
    a, b = (direct(p, pcm) for p in programs)
    block = cut//1280 - 1
    prior = [(w, k) for w, k in a if k < block]
    immediate = strict and i == 602
    if (a != prior + [(1, block)] or not b or b[:-1] != prior
            or (b != a if immediate else b[-1][1] <= block)
            or b[-1][0] != (1 if i in (231, 602) else 2)):
        raise ValueError(f"Missing pending control {i}: {a}, {b}")
    for cmd, events in zip(drivers, (a, b)):
        native(cmd, pcm, events)
    report = dict(before=a, after=b, delta_ms=40*(b[-1][1]-block))
    if transitions:
        if late:
            # Stop after the old 14-frame deadline but before frame 15.
            # Window 115 with a 10 ms lead has WO peaks 131 and 146.
            if not strict or i != 115 or block != 99 or b[-1] != (2, 110):
                raise ValueError("Missing extended deadline control")
            cut = 110 * 1280
            report["late_cut"] = cut
        # finish flushes pending K1. Teardown cannot retract an emitted K1.
        delivered = a if immediate else prior
        if direct(programs[1], pcm[:cut]) != prior + [(1, cut//1280-1)]:
            raise ValueError("Unexpected finite K1 at the proposed boundary")
        native(drivers[1], pcm[:cut], delivered)
        native(drivers[1], pcm, b, "--scene", str(cut))
        # Align the repeated control to both the 480- and 640-sample clocks.
        lead = len(pcm)-cut+32000
        lead += (-lead) % 3840
        suffix = pcm[cut:].ljust(lead, b"\0") + pcm
        resumed = direct(programs[1], suffix)
        if resumed != [(w, k+lead//1280) for w, k in b]:
            raise ValueError(f"Unexpected recovery control {i}: {resumed}")
        expected = delivered + [(w, k+cut//1280) for w, k in resumed]
        for mode in ("--pause", "--toggle", "--restart"):
            native(drivers[1], pcm[:cut]+suffix, expected, mode, str(cut))
        report["resumed"] = expected
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "baseline", "candidate", "before", "after", "qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phases", action="store_true", help="Check 12 input offsets per window")
    mode.add_argument("--strict", action="store_true",
                      help="Require immediate 602 delivery in the strict phase trial")
    args = parser.parse_args()
    programs = [args.baseline.resolve(), args.candidate.resolve()]
    drivers = [native_command(p, args.qemu_arm, args.rootfs, args.arm_lib) for p in (args.before, args.after)]

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs + [cmd[-1] for cmd in drivers] + [args.qemu_arm]]

    initial = hashes()
    if len(set(initial)) != len(initial):
        parser.error("Need distinct binaries")
    report = {}
    for i, pcm, cut, target in cases(args.root):
        if not 0 < cut < len(pcm) or cut % 1280:
            raise ValueError("Invalid boundary")
        report[i] = dict(pcm=sha256(pcm).hexdigest(), cut=cut)
        if args.phases:
            report[i]["target"] = target
            if not args.dry_run:
                report[i]["phases"] = phases(pcm, target, programs, drivers)
        elif not args.dry_run:
            report[i].update(check(i, pcm, cut, programs, drivers, i in (115, 231, 602),
                                   strict=args.strict))
            if args.strict and i == 115:
                report[i]["extended"] = check(i, bytes(320)+pcm, cut, programs, drivers,
                                              True, strict=True, late=True)
    if initial != hashes():
        raise ValueError("Binaries changed")
    print(json.dumps(dict(hashes=initial, cases=report), sort_keys=True))


if __name__ == "__main__":
    main()
