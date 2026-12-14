"""Compare finite replay and feed-only delivery at strict Z decision boundaries."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_pending_native as pending, pcr02_field_pair as field
else:
    import pcr02_pending_native as pending
    import pcr02_field_pair as field


def observe(command, flag, mode, pcm):
    result = subprocess.run([*command, flag], input=pcm, capture_output=True, check=True, timeout=180)
    if pending.identity(result) != (pending.FOLDED, pending.PACK):
        raise ValueError("Unexpected model identity")
    ids, ends = field.observed_delivery(result, len(pcm)//2, mode)
    bounds = [line for line in result.stderr.splitlines() if line.startswith(b"R1_BOUNDS ")]
    return result.stdout, list(zip(ids, ends)), bounds


def compare(command, pcm):
    direct = observe(command, "--live-delivery", "block", pcm)
    split = observe(command, "--split-live", "split", pcm)
    if direct != split:
        raise ValueError("Feed fragmentation changed events, bounds or delivery blocks")
    return direct


def cases(root):
    for index, audio, cut, _ in pending.cases(root):
        yield index, "cut", audio[:cut]
        yield index, "full", audio
    clips = pending.development_clips(root)
    pcm = b"".join(p for _, p in clips)
    if len(clips) != 130 or len(pcm) != 6825384:
        raise ValueError("Unexpected development stream")
    yield 130, "stream", pcm


def check(index, mode, size, finite, live):
    if mode == "cut" and index != 602:
        if finite != live+[(1, size)]:
            raise ValueError("Expected one additional K1 at finish")
        return 1
    if live != finite:
        raise ValueError("Unexpected finite replay difference")
    if mode == "full":
        if not live or live[-1][0] != (1 if index in (231, 602) else 2):
            raise ValueError("Unexpected full-window word")
    if mode == "stream" and {w for w,_ in live} != {1, 2}:
        raise ValueError("Both words required")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "replay"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("qemu-arm", "rootfs", "arm-replay", "adapter", "arm-lib"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    arm = (args.qemu_arm, args.rootfs, args.arm_replay, args.adapter, args.arm_lib)
    if any(arm) and not all(arm):
        parser.error("Supply all ARM inputs or none")
    programs = [args.replay]
    if all(arm):
        driver = pending.native_command(args.adapter, args.qemu_arm, args.rootfs, args.arm_lib)
        emulator = [args.qemu_arm, "-cpu", "max", "-L", args.rootfs, args.arm_replay.resolve()]
        programs.extend((args.arm_replay, args.adapter, args.qemu_arm))
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs]
    initial = hashes()
    digest, counts, windows = sha256(), Counter(), []
    for index, mode, pcm in cases(args.root):
        digest.update(sha256(pcm).digest())
        counts["inputs"] += 1
        if args.dry_run:
            continue
        data, live, _ = compare([args.replay.resolve()], pcm)
        _, finite, _ = observe([args.replay.resolve()], "--delivery", None, pcm)
        counts["finish_only"] += check(index, mode, len(pcm)//2, finite, live)
        if mode == "stream":
            counts["stream_events"] = len(live)
        else:
            windows.append(dict(index=index, mode=mode, live=live, finite=finite))
            if all(arm):
                if compare(emulator, pcm)[:2] != (data, live):
                    raise ValueError("Host and ARM differ")
                pending.native(driver, pcm, [(w, (end-1)//640) for w,end in live])
                counts["arm_windows"] += 1
    if initial != hashes() or counts["inputs"] != 15:
        raise ValueError("Incomplete replay or changed binary")
    print(json.dumps(dict(dry_run=args.dry_run, programs=initial, pcm=digest.hexdigest(),
                          totals=counts, windows=windows), sort_keys=True))


if __name__ == "__main__":
    main()
