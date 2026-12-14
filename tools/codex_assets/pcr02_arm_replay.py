"""Compare R1 host and ARM events and delivery positions on joined development PCM."""
import argparse
from hashlib import sha256
import json
import re
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_field_pair import observed_delivery
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_field_pair import observed_delivery
    from pcr02_r1_stream import development_clips


def identity(result):
    stats, = (line for line in result.stderr.splitlines() if line.startswith(b"bytes="))
    def digest(prefix):
        token, = (field for field in stats.split() if field.startswith(prefix))
        value = token[len(prefix):]
        if not re.fullmatch(rb"[a-f0-9]{64}", value):
            raise ValueError("Invalid replay identity")
        return value.decode()
    return digest(b"model="), digest(b"pack=")


def compare(host, arm, pcm):
    model, pack = identity(host)
    if identity(arm) != (model, pack):
        raise ValueError("Model or pack differs")
    ids, ends = observed_delivery(host, len(pcm) // 2)
    if not ids or observed_delivery(arm, len(pcm) // 2) != (ids, ends):
        raise ValueError("Missing events or mismatched callback positions")
    if host.stdout != arm.stdout:
        raise ValueError("Event bytes differ")
    return dict(model=model, pack=pack, events=len(ids), k1=ids.count(1), k2=ids.count(2),
                event_sha256=sha256(host.stdout).hexdigest(),
                delivery_sha256=sha256(b"\n".join(
                    line for line in host.stderr.splitlines()
                    if line.startswith(b"R1_DELIVERY "))).hexdigest())


def split_cases(clips):
    # Development positions from the three-offset and 30-phase comparisons.
    for i, offsets, tail in ((56, (10, 20), 280), (62, (10, 20), 280),
                             (35, (604, 605, 617, 619, 620, 621), 250),
                             (62, (601, 602, 603), 250)):
        label, audio = clips[i]
        if label != 2 or not audio or len(audio) % 2:
            raise ValueError("Expected a K2 development clip")
        for ms in offsets:
            yield i, ms, bytes(ms*32) + audio + bytes(tail*32)


def check_gain(before, host, arm, pcm):
    if identity(before) != identity(host) or observed_delivery(before, len(pcm)//2) != ([], []):
        raise ValueError("Expected a missed baseline with the same model and pack")
    report = compare(host, arm, pcm)
    if report["events"] != 1 or report["k2"] != 1:
        raise ValueError("Expected one recovered K2")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "host", "arm", "qemu-arm", "rootfs"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu", choices=["max", "cortex-a15"], default="cortex-a15")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--split-baseline", type=Path,
                        help="Verify 13 split-pair recovery controls against this host baseline")
    args = parser.parse_args()
    clips = development_clips(args.root)
    def run(data, *command):
        return subprocess.run([*command, "--delivery"], input=data, capture_output=True,
                              timeout=1200, check=True)

    def emulate(data):
        return run(data, args.qemu_arm.resolve(strict=True), "-cpu", args.cpu, "-L",
                   args.rootfs.resolve(strict=True), args.arm.resolve(strict=True))

    if args.split_baseline:
        probes = []
        for i, offset, data in split_cases(clips):
            item = dict(index=i, offset_ms=offset, pcm_sha256=sha256(data).hexdigest())
            if not args.dry_run:
                item.update(check_gain(run(data, args.split_baseline.resolve(strict=True)),
                                       run(data, args.host.resolve(strict=True)), emulate(data), data))
            probes.append(item)
        print(json.dumps(dict(probes=probes, cpu=args.cpu, inference=not args.dry_run)))
        return
    pcm = b"".join(data for _, data in clips)
    report = dict(clips=len(clips), stream_bytes=len(pcm), pcm_sha256=sha256(pcm).hexdigest(),
                  cpu=args.cpu, inference=not args.dry_run)
    if not args.dry_run:
        host = run(pcm, args.host.resolve(strict=True))
        arm = emulate(pcm)
        report.update(compare(host, arm, pcm))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
