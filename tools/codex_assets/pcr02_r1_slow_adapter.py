"""Offline callback boundaries for the single-owner ARM slow-retry test driver."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_native_host as native, pcr02_r1_slow_retry as retry
    from .pcr02_r1_slow_queue import PCM, DENSE_PCM, dense_audio
else:
    import pcr02_native_host as native, pcr02_r1_slow_retry as retry
    from pcr02_r1_slow_queue import PCM, DENSE_PCM, dense_audio


def timeline(result, size):
    words = native.check_events(result, size)
    positions = [row[len(b"hit_block="):] for row in result.stderr.splitlines()
                 if row.startswith(b"hit_block=")]
    if (result.returncode or not all(pos.isdigit() for pos in positions)
            or sum(row.startswith(b"forwarded=") for row in result.stderr.splitlines()) != 1):
        raise ValueError("Invalid adapter status")
    blocks = list(map(int, positions))
    if len(blocks) != len(words) or any(b < 0 or b*1280 >= size for b in blocks):
        raise ValueError("Invalid callback blocks")
    return list(zip(words, blocks))


def reference(sdk, study, data, offset):
    sdk_run = subprocess.run([sdk, "--live-timing"], input=data, capture_output=True,
                             timeout=60, check=True)
    primary = retry.soak.sdk_score(sdk_run, len(data)//2, [], retry.soak.sdk_models()[1])["callbacks"]
    run = subprocess.run([study, "--balanced", "--warm"], input=data, capture_output=True,
                         timeout=60, check=True)
    added, _ = retry.parse(run.stdout.decode(), len(data)//2, primary)
    return [(word, offset+(end-1)//640) for word, end in sorted(primary+added, key=lambda v: v[1])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("pcm", "sdk", "study", "adapter", "qemu", "rootfs", "arm-lib"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dense", action="store_true", help="Verify 36 slow K2 callbacks")
    mode.add_argument("--negative-root", type=Path,
                   help="Only test the historical doubled-speed false trigger, using the local development root")
    args = p.parse_args()
    data = args.pcm.read_bytes()
    if sha256(data).hexdigest() != PCM:
        raise ValueError("Expected adjacent controls")
    command = native.native_command(args.adapter, args.qemu, args.rootfs, args.arm_lib)

    def hashes():
        return {key: sha256(getattr(args, key).read_bytes()).hexdigest()
                for key in ("pcm", "sdk", "study", "adapter", "qemu")}

    report = dict(artifacts=hashes(), cases={})
    if args.dense:
        dense = dense_audio(data)
        report["dense_pcm"] = DENSE_PCM
    if args.negative_root:
        groups, pcm = retry.soak.load(args.negative_root / "himia-hardneg-20260928")
        stream, _ = retry.soak.assemble([pcm[n] for names in groups.values() for n in names], [])
        window = stream[148362240*2:(148556800+32000)*2]
        del stream, pcm
        digest = sha256(window).hexdigest()
        if digest != "66d4543758780301d2cc06fa95bb80c5e45f45eac5f622a23d5b8ad0e9828d12":
            raise ValueError("Unexpected negative window")
        report["negative_window"] = digest
    if args.dry_run:
        print(json.dumps(report, sort_keys=True))
        return

    def check(name, pcm, expected, *flags):
        result = subprocess.run([*command, *flags], input=pcm, capture_output=True, timeout=100, check=True)
        observed = timeline(result, len(pcm))
        if observed != expected:
            raise ValueError(f"{name}: expected {expected}, observed {observed}")
        report["cases"][name] = observed

    if args.dense:
        expected = [(2, (64560+i*50400-1)//640) for i in range(36)]
        if reference(args.sdk, args.study, dense, 0) != expected:
            raise ValueError("Changed dense controls")
        check("dense", dense, expected)
        if report["artifacts"] != hashes():
            raise ValueError("Changed inputs")
        print(json.dumps(report, sort_keys=True))
        return
    if args.negative_root:
        for ms in (0, 5, 55):
            clip = bytes(ms*32) + window
            if reference(args.sdk, args.study, clip, 0):
                raise ValueError("Unexpected negative reference event")
            check(f"near_{ms}", clip, [])
        if report["artifacts"] != hashes():
            raise ValueError("Changed inputs")
        print(json.dumps(report, sort_keys=True))
        return

    whole = reference(args.sdk, args.study, data, 0)
    if whole != [(2, 100), (2, 155), (1, 204), (2, 314)]:
        raise ValueError("Changed positive controls")
    check("normal", data, whole)
    # Mirror r1_slow_sessions.c. K1 ends at 25680 samples, not at the
    # delivery boundary 26240. K2 is at the old suppression limit or 480 past it.
    for frame in (0, 1):
        start = 12000 - 480*frame
        clip = data[105120*2:132000*2] + data[start*2:70000*2]
        expected = [(1, 40), (2, 124)]
        if reference(args.sdk, args.study, clip, 0) != expected:
            raise ValueError("Changed suppression boundary control")
        check(f"suppression_plus_{480*frame}", clip, expected)
    for start, expected in ((15360, [(2, 100), (2, 179)]), (40000, [(2, 100)])):
        clip = data[:65760*2] + data[start*2:70000*2]
        if reference(args.sdk, args.study, clip, 0) != expected:
            raise ValueError("Changed repeat control")
        check(f"repeat_from_{start}", clip, expected)
    check("disabled", data, [], "--disabled")
    for end in (64559, 64560):
        clip = data[:2*end]
        expected = reference(args.sdk, args.study, clip, 0)
        if expected != ([(2, 100)] if end == 64560 else []):
            raise ValueError("Changed partial tail control")
        check(f"tail_{end}", clip, expected)
    for split in (100, 101, 314):
        boundary = split*1280
        before = reference(args.sdk, args.study, data[:boundary], 0)
        after = reference(args.sdk, args.study, data[boundary:], split)
        for mode in ("pause", "toggle", "restart", "scene"):
            expected = whole if mode == "scene" else before+after
            check(f"{mode}_{split}", data, expected, "--"+mode, str(boundary))
    if report["artifacts"] != hashes():
        raise ValueError("Changed inputs")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
