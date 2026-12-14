"""Contrast digital silence, one PCM count and short suffixes, without changing source labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

if __package__:
    from . import pcr02_r1_blocks as blocks
    from .pcr02_native_host import native_command, run_native
    from .pcr02_r1_tail import parse_delivery
else:
    import pcr02_r1_blocks as blocks
    from pcr02_native_host import native_command, run_native
    from pcr02_r1_tail import parse_delivery


def pulse(index, value):
    if not 0 <= index < 4480 or value not in (-1, 1):
        raise ValueError("Expected one signed PCM count in 280 ms")
    buf = bytearray(8960)
    struct.pack_into("<h", buf, 2*index, value)
    return bytes(buf)


def controls(clips):
    label, pcm = clips[61]
    tails = [(i, p[:8960]) for i, (word, p) in enumerate(clips) if not word and len(p) >= 32000]
    if (label != 1 or sha256(pcm).hexdigest() !=
            "4de7e424aebcb2009ce57a46c83155fabc550d8628408d1ce97e3f08ce264118"
            or len(tails) != 42 or tails[61 % 42][0] != 79 or sha256(tails[61 % 42][1]).hexdigest()
            != "0fdc9decc8ccbb61c16891b3cdf2b25835750553cbef78be70fe78eda0b0cfc5"):
        raise ValueError("Unexpected development inputs")
    yield "zero", 61, pcm + bytes(8960)
    for index, tail in tails:
        yield "negative", index, pcm + tail
    for index in range(0, 800, 8):
        for sign in (1, -1):
            yield "positive" if sign == 1 else "negative_pulse", index, pcm + pulse(index, sign)
    for ms in range(30):
        for name, tail in (("quiet", bytes(8960)), ("one", pulse(200, 1))):
            yield name, ms, bytes(ms*32) + pcm + tail


def observe(exe, pcm):
    result = subprocess.run([exe, "--delivery"], input=pcm, capture_output=True,
                            timeout=90, check=True)
    if blocks.identity(result) != (blocks.FOLDED, blocks.PACK):
        raise ValueError("Unmatched model or frontend")
    return parse_delivery(result, pcm), result


def context_probe(clips, exe):
    # Align both model frames and 640-sample feed blocks with the joined stream.
    if clips[124][0] != 1 or clips[125][0] != 2:
        raise ValueError("Unexpected context pair")
    start = sum(len(p) for _, p in clips[:124])//2
    origin = (start-8*16000)//1920*1920
    target = clips[124][1]
    stop = start + len(target)//2
    pcm = b"".join(p for _, p in clips)
    before, after = pcm[2*origin:2*start], pcm[2*stop:2*stop+32000]
    if origin < 0 or len(after) != 32000:
        raise ValueError("Missing context")
    def local(events, base):
        return [(word, base+first-start, base+last-stop, base+delivery-stop)
                for word, first, last, delivery in events
                if start <= base+first < stop]
    result = {"joined": local(observe(exe, pcm)[0], 0)}
    for condition, mute in (("window", ()), ("no_previous", (0,)), ("no_target", (1,)),
                            ("no_next", (2,)), ("isolated", (0, 2))):
        audio = b"".join(bytes(len(p)) if i in mute else p
                         for i, p in enumerate((before, target, after)))
        result[condition] = local(observe(exe, audio)[0], origin)
    if result["window"] != result["joined"]:
        raise ValueError("Window did not reproduce joined decision")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("native", "qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.native and any((args.qemu_arm, args.rootfs, args.arm_lib)):
        parser.error("Supply the baseline native adapter")
    native = (native_command(args.native, args.qemu_arm, args.rootfs, args.arm_lib)
              if args.native else None)
    exes = (args.baseline.resolve(), args.candidate.resolve())
    def hashes():
        return [sha256(path.read_bytes()).hexdigest() for path in exes]
    binaries = hashes()
    if binaries[0] == binaries[1]:
        parser.error("Expected distinct builds")
    clips = blocks.development_clips(args.root)
    jobs = list(controls(clips))
    report = dict(binaries=binaries, jobs=len(jobs), dry_run=args.dry_run,
                  controls_sha256=sha256(b"".join(sha256(p).digest() for _, _, p in jobs)).hexdigest())
    if not args.dry_run:
        def probe(job):
            kind, index, pcm = job
            output = []
            for exe in exes:
                events, _ = observe(exe, pcm)
                if events and (len(events) != 1 or events[0][0] != 1):
                    raise ValueError("Unexpected word or multiple hits")
                output.append(events)
            return kind, index, output

        def check_clip(pair):
            i, (_, pcm) = pair
            changed = []
            for exe in exes:
                events = [observe(exe, pcm + tail)[0]
                          for tail in (bytes(8960), pulse(200, 1), pulse(200, -1))]
                changed.append(any(row != events[0] for row in events[1:]))
            return i, changed

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(probe, jobs))
            sensitivity = list(pool.map(check_clip, enumerate(clips)))
        report["builds"] = []
        for k in range(2):
            counts = Counter(kind for kind, _, outputs in results if outputs[k])
            phase = {kind: {i for tag, i, out in results if tag == kind and out[k]}
                     for kind in ("quiet", "one")}
            report["builds"].append(dict(hits=counts, context124=context_probe(clips, exes[k]),
                phase_changes=sorted(phase["quiet"] ^ phase["one"]),
                affected_clips=[i for i, changed in sensitivity if changed[k]]))
        if native:
            checked = 0
            for kind, index, pcm in jobs:
                if (kind, index) not in {("zero", 61), ("positive", 200), ("negative_pulse", 200),
                                         ("negative", 79)}:
                    continue
                events, ref = observe(exes[0], pcm)
                ids = run_native(native, pcm, control=ref)
                if ids != [e[0] for e in events]:
                    raise ValueError("Native callback mismatch")
                checked += 1
            if checked != 4:
                raise ValueError("Missing native controls")
            report["baseline_native"] = checked
        if hashes() != binaries:
            raise ValueError("Replay changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
