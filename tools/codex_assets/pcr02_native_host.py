"""Check PCR02 business callbacks against direct R1 replay on the same unpadded PCM."""
import argparse
import hashlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_field_pair import observed_delivery
    from .pcr02_arm_replay import identity
    from .pcr02_qivw_pair import classify, parse_replay, replay, unique_keys
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_field_pair import observed_delivery
    from pcr02_arm_replay import identity
    from pcr02_qivw_pair import classify, parse_replay, replay, unique_keys
    from pcr02_r1_stream import development_clips


def check_events(result, size):
    rows = [json.loads(line, object_pairs_hook=unique_keys) for line in result.stdout.splitlines()]
    expected = f"forwarded={size} hits={len(rows)} posts={len(rows)}".encode()
    if result.stderr.splitlines().count(expected) != 1:
        raise ValueError("Missing audio or callback accounting")
    ids = []
    for row in rows:
        entry, = row["rlt"]
        word = {"你好小窝": 1, "小窝小窝": 2}[entry["keyword"]]
        if (row["engine"] != "kws" or type(entry["slot"]) is not int
                or entry["slot"] != 2 - word or entry["confidence"] != -1):
            raise ValueError("Incorrect native event")
        ids.append(word)
    return ids


def native_command(program, emulator=None, rootfs=None, libraries=None):
    if emulator is None and rootfs is None and libraries is None:
        return (program.resolve(),)
    if None in (emulator, rootfs, libraries):
        raise ValueError("Supply --qemu-arm, --rootfs and --arm-lib together")
    root = rootfs.resolve(strict=True)
    lib = libraries.resolve(strict=True)
    if not (root / "lib/ld-linux-armhf.so.3").is_file() or not (lib / "libzmq.so.5").is_file():
        raise ValueError("Missing ARM loader or staged ZeroMQ")
    if ":" in str(lib) or any(lib.glob("libmsc.so*")):
        raise ValueError("Expected a single isolated ARM library directory")
    return (emulator.resolve(strict=True), "-cpu", "max", "-L", root, "-E",
            "LD_LIBRARY_PATH=" + str(lib), program.resolve(strict=True))


def run_native(program, pcm, *options, control=None):
    if isinstance(program, Path):
        program = native_command(program)
    result = subprocess.run([*program, *options], input=pcm, check=True,
                            capture_output=True, timeout=90 + len(pcm) / 32000)
    if control is not None:
        expected = [(json.loads(line)["end_sample"] - 1) // 640 for line in control.stdout.splitlines()]
        actual = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
                  if line.startswith(b"hit_block=")]
        if actual != expected:
            raise ValueError("Callback block discrepancy")
    return check_events(result, len(pcm))


def sdk_control(program, pcm, active):
    result = subprocess.run([program, "--live-delivery"], input=pcm, check=True,
                            capture_output=True, timeout=90 + len(pcm)/32000)
    current = identity(result)
    if active is not None and current != active:
        raise ValueError("SDK identity changed")
    ids, ends = observed_delivery(result, len(pcm)//2, "block")
    return list(zip(ids, [(end-1)//640 for end in ends])), current


def check_live(native, pcm, expected, *options):
    result = subprocess.run([*native, *options], input=pcm, check=True,
                            capture_output=True, timeout=120 + len(pcm)/8000)
    words = check_events(result, len(pcm))
    blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
              if line.startswith(b"hit_block=")]
    if len(blocks) != len(words) or list(zip(words, blocks)) != expected:
        raise ValueError(f"Live callback discrepancy {options}")


def sdk_live(args, clips):
    direct = args.replay.resolve(strict=True)
    stream = b"".join(pcm for _, pcm in clips)
    events, active = sdk_control(direct, stream, None)
    if {word for word, _ in events} != {1, 2}:
        raise ValueError("Missing stream controls")

    def verify(item):
        i, (label, pcm) = item
        expected, _ = sdk_control(direct, pcm, active)
        check_live(args.native, pcm, expected)
        counts = Counter({classify(label, [w for w, _ in expected]): 1})
        if i < 20 and label:
            if len(expected) != 1 or expected[0][0] != label or expected[0][1] < 1:
                raise ValueError("Missing positive control before reset")
            check_live(args.native, pcm, [], "--disabled")
            # Split immediately before the actual callback block. No EOF flush.
            block = expected[0][1]
            cut = 1280*block
            left, _ = sdk_control(direct, pcm[:cut], active)
            right, _ = sdk_control(direct, pcm[cut:], active)
            reset = left + [(word, block+k) for word, k in right]
            if reset == expected:
                raise ValueError("Reset control does not distinguish retained context")
            for mode in ("--pause", "--toggle", "--restart"):
                check_live(args.native, pcm, reset, mode, str(cut))
            check_live(args.native, pcm, expected, "--scene", str(cut))
            counts["lifecycle"] += 1
        return counts

    counts = Counter()
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(verify, enumerate(clips)):
            counts.update(row)
    if counts["lifecycle"] != 10:
        raise ValueError("Unexpected SDK control count")
    check_live(args.native, stream, events)
    print(json.dumps(dict(isolated=counts, stream_events=len(events), model=active[0], pack=active[1],
                          stream_bytes=len(stream), stream_sha256=hashlib.sha256(stream).hexdigest())))


def compare(native, direct, item):
    i, (label, pcm) = item
    control = subprocess.run([direct.resolve()], input=pcm, capture_output=True, check=True, timeout=90)
    ids = parse_replay(control, pcm)
    if run_native(native, pcm, control=control) != ids:
        raise ValueError(f"Event discrepancy at index {i}")
    counts = Counter({classify(label, ids): 1})
    if i < 20 and label:
        if ids != [label] or run_native(native, pcm, "--disabled"):
            raise ValueError("Missing positive control or disabled wakeup")
        counts["disabled"] += 1
        bounds, = [line for line in control.stderr.splitlines() if line.startswith(b"R1_BOUNDS ")]
        key, first, last = map(int, bounds.split()[1:])
        cut = ((720 + (first + last) * 240) // 640) * 1280
        if key != label or not 720 + first * 480 < cut // 2 < 720 + last * 480:
            raise ValueError("Invalid pause position")
        expected = replay(direct, pcm[:cut]) + replay(direct, pcm[cut:])
        if run_native(native, pcm, "--pause", str(cut)) != expected:
            raise ValueError("Stale context across pause")
        counts["pause_checked"] += 1
        counts["pause_events"] += len(expected)
    return counts


def check_send_stats(mode, stats):
    pending = stats.get("pending_at_release")
    refused = stats.get("refused")
    if pending is None or refused is None or refused < 0 or stats["capture"] > stats["input"]:
        raise ValueError("Incomplete send probe")
    if (mode == "limited") != (refused > 0) or (mode == "limited" and pending != 32):
        raise ValueError("Unexpected audio admission count")
    if mode == "locked":
        if pending != -1 or not stats["reclaimed"]:
            raise ValueError("Expected contention without a queue measurement")
    elif (pending < 2 or stats["capture"] + 1280 * refused != stats["input"] or
          stats["reclaimed"] or stats["missed"] or stats["forwarded"] != stats["input"]):
        raise ValueError("Unexpected audio loss under write pressure")


def check_reconnect(mode, frames, stats):
    previous = {"reconnect": 32, "guarded": 0}[mode]
    if frames <= 36 or stats != dict(previous=previous, offline=4, fresh=frames-36,
                                     sent=frames-36+previous):
        raise ValueError("Unexpected reconnect audio accounting")


def check_handoff(mode, cycles, frames, stats):
    leaked = {"handoff": cycles, "stamp-only": cycles, "epoch-only": 0, "integrated": 0,
              "fixed": 0, "stalled": 0}[mode]
    expected = dict(cycles=cycles, queued_old=24*leaked, delayed_old=4*leaked,
                    invalid_time=4*cycles if mode in ("handoff", "epoch-only") else 0,
                    offline=4*cycles, fresh=(32 if mode == "stalled" else frames-36)*cycles)
    if not 1 <= cycles <= 64 or frames <= 37 or stats != expected:
        raise ValueError("Capture to send accounting mismatch")


def check_outbox(mode, cycles, frames, stats):
    stalled = mode == "stalled"
    fresh = 32 if stalled else frames-36
    size = stats.get("box_bytes", 0)
    if (mode not in ("fixed", "stalled") or not 1 <= cycles <= 64 or frames <= 68 or
            not 35*1280 <= size <= 48*1024 or
            stats != dict(box_bytes=size, peak=32 if stalled else 24, refused_full=(frames-36-fresh)*cycles,
                          purged=23*cycles, failed=cycles, stale=4*cycles, sent=1+(1+fresh)*cycles)):
        raise ValueError("Unexpected outbox accounting")


def handoff_compare(args, cycle):
    cycles = args.outbox or args.handoff
    pcm = cycle * cycles
    control = subprocess.run([args.replay.resolve()], input=pcm, check=True,
                             capture_output=True, timeout=120)
    ids = parse_replay(control, pcm)
    if ids != [2, 1] * cycles:
        raise ValueError(f"Repeated dual keyword control changed: {ids}")
    expected = [(json.loads(line)["end_sample"] - 1) // 640 for line in control.stdout.splitlines()]
    modes = ("fixed", "stalled") if args.outbox else ("handoff", "stamp-only", "epoch-only", "integrated")
    for mode in modes:
        result = subprocess.run([*args.native, "--capture", mode], input=pcm,
                                capture_output=True, timeout=30 + cycles*15)
        if result.returncode or check_events(result, len(pcm)) != ids:
            raise ValueError(f"{mode}: {result.stderr[-500:]!r}")
        blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
                  if line.startswith(b"hit_block=")]
        if blocks != expected:
            raise ValueError("Handoff changed callback positions")
        report, = [line for line in result.stderr.decode().splitlines() if line.startswith("cycles=")]
        stats = unique_keys([(k, int(v)) for k, v in (f.split("=") for f in report.split())])
        check_handoff(mode, cycles, len(cycle)//1280, stats)
        if args.outbox:
            box, = [line for line in result.stderr.decode().splitlines() if line.startswith("box_bytes=")]
            counts = unique_keys([(k, int(v)) for k, v in (f.split("=") for f in box.split())])
            check_outbox(mode, cycles, len(cycle)//1280, counts)
            stats.update(counts)
        print(json.dumps(dict(mode=mode, hits=len(ids), blocks=blocks, **stats)), flush=True)


def capture_compare(args, cases):
    silence = bytes(1280)
    marker = bytes(1272) + b"\x02\x00\x04\x00\x03\x00\x00\x01"
    pcm = silence + cases[0][1] + silence * 45 + cases[1][1] + silence * 12
    if len(pcm) % 1280 or marker in pcm:
        raise ValueError("Invalid probe alignment or collision")
    pcm += marker
    if args.handoff or args.outbox:
        return handoff_compare(args, pcm + silence)
    control = subprocess.run([args.replay.resolve()], input=pcm + silence,
                             check=True, capture_output=True, timeout=90)
    ids = parse_replay(control, pcm + silence)
    if ids != [2, 1]:
        raise ValueError(f"Unexpected positive controls {ids}")
    if args.reconnect:
        size = len(pcm) + len(silence)
        for mode in ("reconnect", "guarded"):
            result = subprocess.run([*args.native, "--capture", mode], input=pcm,
                                    capture_output=True, timeout=45)
            if result.returncode or check_events(result, size) != ids:
                raise ValueError(f"{mode}: {result.stderr[-500:]!r}")
            blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
                      if line.startswith(b"hit_block=")]
            if blocks != [(json.loads(line)["end_sample"] - 1) // 640 for line in control.stdout.splitlines()]:
                raise ValueError("Reconnect callback block mismatch")
            report, = [line for line in result.stderr.decode().splitlines() if line.startswith("previous=")]
            stats = dict(unique_keys([(k, int(v)) for k, v in (f.split("=") for f in report.split())]))
            check_reconnect(mode, size // 1280, stats)
            print(json.dumps(dict(mode=mode, ids=ids, blocks=blocks, **stats)))
        return
    if args.boundary or args.timed:
        result = subprocess.run([*args.native, "--timed" if args.timed else "--boundary"], input=pcm,
                                capture_output=True, timeout=30)
        if result.returncode:
            raise ValueError(f"boundary: {result.stderr[-500:]!r}")
        if check_events(result, len(pcm) + len(silence)) != ids:
            raise ValueError("Boundary event mismatch")
        blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
                  if line.startswith(b"hit_block=")]
        if blocks != [(json.loads(line)["end_sample"] - 1) // 640 for line in control.stdout.splitlines()]:
            raise ValueError("Boundary callback block mismatch")
        report, = [line for line in result.stderr.decode().splitlines() if line.startswith("switches=")]
        stats = {key: int(value) for key, value in (field.split("=") for field in report.split())}
        if stats["switches"] != 2 or stats["filtered_preboundary"] != 0:
            raise ValueError("Unexpected commit boundary result")
        # All delivered slices were compared byte-for-byte in the native host.
        stats["filtered_precommit"] = stats.pop("filtered_preboundary")
        stats["raw_precommit"] = stats.pop("raw_preboundary")
        late = stats["delivered"] - (len(pcm) // 1280 + 1 - 4 * stats["switches"])
        if late != (0 if args.timed else 2):
            raise ValueError("Unexpected number of delayed frames")
        print(json.dumps(dict(ids=ids, blocks=blocks, timed=args.timed, delayed_passed=late, **stats)))
        return
    modes = (("dispatch-paced", "dispatch-slow", "dispatch-overflow", "dispatch-session") if args.dispatch else
             ("locked", "unlocked", "long", "limited") if args.send_probe else
             ("direct", "blocked", "async", "overflow", "session"))
    for mode in modes:
        result = subprocess.run([*args.native, "--capture", mode], input=pcm,
                                capture_output=True, timeout=30)
        if result.returncode:
            raise ValueError(f"{mode}: {result.stderr[-500:]!r}")
        stats = {}
        for line in result.stderr.decode().splitlines():
            if line.startswith(("input=", "forwarded=", "flushed=", "pending_at_release=")):
                stats.update((k, int(v)) for k, v in (field.split("=") for field in line.split()))
        actual = check_events(result, stats["forwarded"])
        if stats["input"] != len(pcm) + len(silence):
            raise ValueError("Input size mismatch")
        blocked = mode in ("blocked", "locked")
        if args.dispatch:
            if mode == "dispatch-paced":
                if stats["missed"] or not 1 <= stats["dispatch_peak"] <= 32:
                    raise ValueError("Unexpected paced queue pressure")
                stats["peak"] = stats.pop("dispatch_peak")
            peak, dropped, flushed, paused = {
                "dispatch-paced": (stats["peak"], 0, 0, 0),
                "dispatch-slow": (27, 0, 0, 0),
                "dispatch-overflow": (32, 3, 0, 0),
                "dispatch-session": (27, 0, 27, 4),
            }[mode]
            if (stats["forwarded"] != stats["input"] or stats["reclaimed"] or
                    stats["capture"] != stats["input"] - 1280 * (dropped + flushed + paused) or
                    (stats["peak"], stats["dropped"], stats["flushed"]) != (peak, dropped, flushed)):
                raise ValueError(f"Capture dispatch mismatch {mode}")
        if args.send_probe:
            check_send_stats(mode, stats)
            if blocked:
                stats["pending_at_release"] = None
            # The separate CaptureRing is unused in this mode.
            del stats["peak"], stats["dropped"]
        if not blocked and actual != ids:
            raise ValueError(f"Capture event mismatch {mode}")
        if blocked and not stats["reclaimed"]:
            raise ValueError("Shared pool pressure was not reproduced")
        if not blocked:
            blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
                      if line.startswith(b"hit_block=")]
            expected = [(json.loads(line)["end_sample"] - 1) // 640
                        for line in control.stdout.splitlines()]
            if blocks != expected:
                raise ValueError(f"Capture callback block mismatch {mode}")
        print(json.dumps(dict(mode=mode, ids=actual, **stats)), flush=True)


def stack_records(stderr, expected):
    records = []
    for line in stderr.splitlines():
        if not line.startswith(b"worker_stack="):
            continue
        match = re.fullmatch(rb"worker_stack=(\d+) written=(\d+) entry=(\d+) fill=(\d+)", line)
        if not match:
            raise ValueError("Malformed worker stack measurement")
        size, written, entry, fill = map(int, match.groups())
        if (size != 524288 or not 0 < entry <= written < size or entry > size // 2 or
                fill != (165 if len(records) % 2 == 0 else 90)):
            raise ValueError("Invalid worker stack range or pattern")
        records.append(dict(written=written, entry=entry, fill=fill))
    if len(records) != expected:
        raise ValueError("Missing or unexpected worker lifetime")
    return records


def worker_stack(args, cases):
    programs = [args.replay.resolve(), Path(args.native[-1]).resolve()]
    def hashes():
        return [hashlib.sha256(path.read_bytes()).hexdigest() for path in programs]
    before = hashes()
    sample = b"".join(data for _, data in cases[:20])
    if not sample or len(sample) % 1280:
        raise ValueError("Restart needs an aligned stream")
    reports = {}
    for mode, pcm, options in (
            ("disabled", sample, ["--disabled"]),
            ("silence", bytes(len(sample)), []),
            ("restart", sample, ["--restart", str(len(sample))]),
            ("continuous", b"".join(data for _, data in cases), [])):
        repeats = 2 if mode == "restart" else 1
        ids, blocks = [], []
        if mode != "disabled":
            control = subprocess.run([programs[0]], input=pcm, capture_output=True,
                                     check=True, timeout=300)
            ids = parse_replay(control, pcm)
            if (mode == "silence" and ids) or (mode != "silence" and set(ids) != {1, 2}):
                raise ValueError("Unexpected stack probe controls")
            blocks = [(json.loads(line)["end_sample"] - 1) // 640
                      for line in control.stdout.splitlines()]
        data = pcm * repeats
        result = subprocess.run([*args.native, *options], input=data, capture_output=True,
                                check=True, timeout=120 + len(data) / 8000)
        actual = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
                  if line.startswith(b"hit_block=")]
        expected = [block + i * (len(pcm) // 1280) for i in range(repeats) for block in blocks]
        if check_events(result, len(data)) != ids * repeats or actual != expected:
            raise ValueError(f"Worker stack callback mismatch in {mode}")
        messages = {1: '你好小窝', 2: '小窝小窝'}
        raw = ''.join('{"rlt":[{"keyword":"%s","slot":%d,"confidence":-1.000000}],"engine":"kws"}\n'
                      % (messages[word], 2 - word) for word in ids * repeats)
        if result.stdout != raw.encode():
            raise ValueError(f"Worker stack message bytes changed in {mode}")
        reports[mode] = dict(bytes=len(data), events=len(actual), pcm=hashlib.sha256(data).hexdigest(),
                             workers=stack_records(result.stderr, repeats))
    if hashes() != before:
        raise ValueError("Binary changed during worker probe")
    print(json.dumps(dict(replay=before[0], native=before[1], reports=reports)))


def suffix_cases(root):
    if __package__:
        from .pcr02_r1_fold import a
    else:
        from pcr02_r1_fold import a
    near = [(i, p) for g, i, w, p, v in a.reviewed(root)
            if g == "near-words" and v == "accepted" and not w]
    if [i for i, _ in near] != [1, 5]:
        raise ValueError("Unexpected near-word controls")
    clean, scenes = a.load(root)
    sources = [(f"near_{i}", 0, p) for i, p in near]
    for i, label in ((9, 1), (6, 2)):
        key = list(clean)[i]
        if clean[key][0] != label:
            raise ValueError("Unexpected far control")
        sources.append((f"far_{i}", label, scenes["far_motor"][key]))
    return [(name, label, ms, a.padded(p, ms)) for name, label, p in sources for ms in range(30)]


def check_suffix(args):
    cases = suffix_cases(args.root)
    if args.dry_run:
        print(json.dumps(dict(clips=len(cases), inference=False)))
        return
    def probe(case):
        name, label, ms, pcm = case
        control = subprocess.run([args.replay.resolve()], input=pcm, capture_output=True,
                                 check=True, timeout=90)
        ids = parse_replay(control, pcm)
        if ids != run_native(args.native, pcm, control=control):
            raise ValueError(f"Callback mismatch for {name} at {ms} ms")
        if ids and (not label or ids != [label]):
            raise ValueError(f"Unexpected trigger for {name} at {ms} ms")
        return name, ms, bool(ids)
    hits = {}
    with ThreadPoolExecutor(3) as pool:
        for name, ms, hit in pool.map(probe, cases):
            offsets = hits.setdefault(name, [])
            if hit:
                offsets.append(ms)
    if not hits["far_9"] or not hits["far_6"]:
        raise ValueError("Missing positive controls")
    print(json.dumps(dict(clips=len(cases), hit_offsets_ms=hits, inference=True)))


def repeat_positions(ids, ends, prior):
    # 16 aligned 108-block pairs. One-based block 54 is the copied tail,
    # block 89 the complete second utterance. Delivery positions are samples.
    offsets = (54, 89) if prior else (89,)
    expected = [(108*i + offset)*640 for i in range(16) for offset in offsets]
    if ids != [2]*len(expected) or ends != expected:
        raise ValueError("Unexpected short-copy or complete-word delivery")


def check_repeat(args):
    if __package__:
        from . import pcr02_r1_blocks as blocks
    else:
        import pcr02_r1_blocks as blocks
    pcm = blocks.chain(args.root)
    digest = hashlib.sha256(pcm).hexdigest()
    if digest != "db08b6e0afcf77f0b26df1598758288b528bab9beca28dcf260bd424cfe4b579":
        raise ValueError("Changed short-copy control PCM")
    report = dict(pcm_sha256=digest, bytes=len(pcm), inference=not args.dry_run)
    if not args.dry_run:
        for prior, path in ((True, args.repeat_prior), (False, args.replay)):
            proc = subprocess.run([path.resolve(), "--delivery"], input=pcm, capture_output=True,
                                  check=True, timeout=120)
            if blocks.identity(proc) != (blocks.FOLDED, blocks.PACK):
                raise ValueError("Unexpected short-copy model")
            ids, ends = blocks.observed_delivery(proc, len(pcm)//2)
            repeat_positions(ids, ends, prior)
            if not prior and run_native(args.native, pcm, control=proc) != ids:
                raise ValueError("Short-copy callback mismatch")
            report["prior" if prior else "retained"] = len(ids)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "native", "replay"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    for name in ("qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--" + name, type=Path, help="ARM user-mode adapter only")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sdk-live", action="store_true",
                       help="Compare non-trace SDK live callbacks and pre-delivery resets")
    modes.add_argument("--repeat-prior", type=Path,
                       help="Check 16 short-copy pairs against the pre-filter host replay")
    modes.add_argument("--suffix", action="store_true", help="Check both near-word and far-field phase controls")
    modes.add_argument("--worker-stack", action="store_true", help="Check isolated worker stack writes and callback blocks")
    modes.add_argument("--paced", action="store_true", help="Only Qwen20 at 40 ms without waiting for delivery")
    modes.add_argument("--capture", action="store_true", help="Two subscribers and a simulated slow sink")
    modes.add_argument("--dispatch", action="store_true", help="Stall the private capture worker across overflow and restart")
    modes.add_argument("--send-probe", action="store_true", help="Compare held and released queue locks during a stalled test write")
    modes.add_argument("--reconnect", action="store_true", help="Replay connection callbacks with pending and delayed audio")
    modes.add_argument("--handoff", type=int, choices=range(1,65), metavar="CYCLES",
                       help="Exercise capture timestamps and delayed sends across 1 to 64 reconnects")
    modes.add_argument("--outbox", type=int, choices=range(1,65), metavar="CYCLES",
                       help="Compare regular and stalled service with a fixed connection queue")
    modes.add_argument("--boundary", action="store_true", help="Restart capture with pending PCM frames")
    modes.add_argument("--timed", action="store_true", help="Also reject delayed frames using capture PTS")
    args = parser.parse_args()
    args.native = native_command(args.native, args.qemu_arm, args.rootfs, args.arm_lib)
    if args.repeat_prior:
        return check_repeat(args)
    if args.suffix:
        return check_suffix(args)
    cases = development_clips(args.root)
    dual = (args.capture or args.dispatch or args.boundary or args.timed or args.send_probe or
            args.reconnect or args.handoff or args.outbox)
    if args.dry_run:
        print(json.dumps(dict(clips=2 if dual else 20 if args.paced else len(cases), inference=False)))
        return
    if args.sdk_live:
        return sdk_live(args, cases)
    if args.worker_stack:
        return worker_stack(args, cases)
    if dual:
        return capture_compare(args, cases)
    if args.paced:
        stream = b"".join(data for _, data in cases[:20])
        control = subprocess.run([args.replay.resolve()], input=stream, capture_output=True,
                                 check=True, timeout=90)
        ids = parse_replay(control, stream)
        if not ids or run_native(args.native, stream, "--paced", control=control) != ids:
            raise ValueError("Paced callback mismatch")
        print(json.dumps(dict(stream_bytes=len(stream), events=len(ids), k1=ids.count(1), k2=ids.count(2))))
        return
    total = Counter()
    with ThreadPoolExecutor(3) as pool:
        for counts in pool.map(lambda x: compare(args.native, args.replay, x), enumerate(cases)):
            total.update(counts)
    if total["pause_checked"] != 10:
        raise ValueError("Unexpected positive controls")
    stream = b"".join(data for _, data in cases)
    control = subprocess.run([args.replay.resolve()], input=stream, capture_output=True,
                             check=True, timeout=90)
    actual = run_native(args.native, stream, control=control)
    if actual != parse_replay(control, stream):
        raise ValueError("Event discrepancy in continuous stream")
    print(json.dumps(dict(isolated=total, stream_bytes=len(stream), stream_events=len(actual),
                          stream_k1=actual.count(1), stream_k2=actual.count(2))))


if __name__ == "__main__":
    main()
