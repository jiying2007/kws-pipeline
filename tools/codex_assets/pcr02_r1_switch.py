"""Measure native wake callbacks across isolated lifecycle boundaries."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_native_host as host
    from . import pcr02_qivw_pair as pair
else:
    import pcr02_native_host as host
    import pcr02_qivw_pair as pair


def direct(exe, pcm):
    result = subprocess.run([exe], input=pcm, capture_output=True, check=True, timeout=30)
    ids = pair.parse_replay(result, pcm)
    return [(word, (json.loads(line)["end_sample"]-1)//640)
            for word, line in zip(ids, result.stdout.splitlines())]


def callbacks(result, size):
    ids = host.check_events(result, size)
    blocks = [int(line.split(b"=")[1]) for line in result.stderr.splitlines()
              if line.startswith(b"hit_block=")]
    if (len(ids) != len(blocks) or any(b < 0 or b*1280 >= size for b in blocks)
            or blocks != sorted(blocks)):
        raise ValueError("Invalid callback positions")
    return list(zip(ids, blocks))


def compare(command, pcm, expected, *args):
    result = subprocess.run([*command, *args], input=pcm, check=True, capture_output=True, timeout=90)
    actual = callbacks(result, len(pcm))
    if actual != expected:
        raise ValueError(f"{args} expected {expected}, observed {actual}")


def inflight(command, stream, exe, control, fence=False):
    block = control[0][1]
    cut = (block+1)*1280
    split = direct(exe, stream[:cut]) + [(w, b+cut//1280) for w, b in direct(exe, stream[cut:])]
    if [w for w, _ in split] != [w for w, _ in control]:
        raise ValueError("Missing recovery control")
    counts = Counter()
    for mode in (("raw", "drain", "fence") if fence else ("raw", "drain")):
        result = subprocess.run([*command, "--inflight", mode, str(block)], input=stream,
                                check=True, capture_output=True, timeout=90)
        if callbacks(result, len(stream)) != split:
            raise ValueError("Unexpected callback after release")
        rows = [line for line in result.stderr.splitlines() if line.startswith(b"inflight ")]
        late = int(mode == "raw")
        closing = int(mode == "drain")
        expected = (f"inflight late_post={late} late_pcm={late} closing_post={closing} "
                    f"closing_pcm={closing}").encode()
        if rows != [expected]:
            raise ValueError("Unexpected in-flight accounting")
        probe = [line for line in result.stderr.splitlines() if line.startswith(b"post_probe ")]
        sink = [line for line in result.stderr.splitlines() if line.startswith(b"fence ")]
        if mode == "fence":
            receipt = (f"fence rejected_post=1 rejected_pcm=1 accepted_post=1 "
                       f"bytes={len(stream)-1280}").encode()
            if probe or sink != [receipt]:
                raise ValueError("Stale completion or incorrect sink PCM")
            counts["fence_rejected_post"] += 1
            counts["fence_rejected_pcm"] += 1
        elif sink:
            raise ValueError("Unexpected session fence")
        if probe:
            if probe != [f"post_probe detected={late}".encode()]:
                raise ValueError("Unexpected completion dispatch")
            counts[mode+"_probe"] += 1
            counts[mode+"_redispatch"] += late
        counts[mode] += 1
        counts[mode+"_late_post"] += late
        counts[mode+"_late_pcm"] += late
    return counts


def input_trial(command, stream, exe, control):
    counts = Counter()
    for mode, hits, posts in (("pre", 1, 1), ("hit", 2, 1), ("pcm", 2, 2)):
        block = control[0][1] + int(mode == "pcm")
        cut = (block+1)*1280
        split = direct(exe, stream[:cut]) + [(w, b+cut//1280) for w, b in direct(exe, stream[cut:])]
        if [w for w, _ in split] != [w for w, _ in control] or split[1][1] <= block:
            raise ValueError("Invalid input boundary control")
        result = subprocess.run([*command, "--inflight", mode, str(block)], input=stream,
                                check=True, capture_output=True, timeout=90)
        if callbacks(result, len(stream)) != split:
            raise ValueError("Input token changed upstream callbacks")
        rows = [line for line in result.stderr.splitlines()
                if line.startswith((b"input ", b"inflight ", b"post_probe ", b"fence "))]
        expected = f"input hits={hits} posts={posts} rejected_pcm=1 bytes={len(stream)-1280}".encode()
        if rows != [expected, b"inflight late_post=0 late_pcm=0 closing_post=0 closing_pcm=0"]:
            raise ValueError("Incorrect input token accounting")
        counts[mode] += 1
    return counts


def pipeline_trial(command, stream, exe, control, bounded=False, capacity=None):
    block = control[0][1]
    cut = (block+1)*1280
    split = direct(exe, stream[:cut]) + [(w, b+cut//1280) for w, b in direct(exe, stream[cut:])]
    if [w for w, _ in split] != [w for w, _ in control] or split[1][1] <= block:
        raise ValueError("Invalid delayed consumer control")
    options = ["--pipeline", str(block)]
    if bounded:
        depth, backlog = capacity or (8, 12)
        if split[1][1] <= block + backlog + 2:
            raise ValueError("Insufficient room for bounded queue stall")
        options = ["--bounded", str(block), str(split[1][1])]
        if capacity:
            options += [str(depth), str(backlog)]
    result = subprocess.run([*command, *options], input=stream,
                            check=True, capture_output=True, timeout=90)
    if callbacks(result, len(stream)) != split:
        raise ValueError("Unexpected upstream event")
    messages = [line for line in result.stderr.splitlines() if line.startswith(b"retained_json=")]
    if messages != [b"retained_json=" + result.stdout.splitlines()[1]]:
        raise ValueError("Delayed payload mismatch")
    if bounded:
        rows = [line for line in result.stderr.splitlines() if line.startswith(b"bounded ")]
        loss = max(0, backlog-depth)
        peak, gaps = min(depth, backlog)+1, int(loss > 0)
        kept = len(stream) - (1+loss)*1280
        if rows != [f"bounded peak={peak} full={loss} stale=1 gaps={gaps} bytes={kept}".encode()]:
            raise ValueError("Incorrect bounded queue accounting")
        counts = Counter(full=loss, stale=1, gaps=gaps, kept_bytes=kept, kept_event=1)
        if capacity:
            line, = [line for line in result.stderr.splitlines() if line.startswith(b"capacity ")]
            prefix = f"capacity depth={depth} backlog={backlog} queue=".encode()
            if not line.startswith(prefix) or not line[len(prefix):].isdigit():
                raise ValueError("Incorrect capacity report")
            size = int(line[len(prefix):])
            if size < (depth+1)*1280:
                raise ValueError("Invalid queue footprint")
            counts["queue_size_"+str(size)] = 1
        return counts
    rows = [line for line in result.stderr.splitlines() if line.startswith(b"pipeline ")]
    expected = (f"pipeline commit=1 capture=2 invalid=2 old_bytes={cut} "
                f"new_bytes={len(stream)-cut} control=2 kept=1").encode()
    if rows != [expected]:
        raise ValueError("Incorrect delayed consumer accounting")
    return Counter(commit=1, capture=2, invalid=2, old_bytes=cut,
                   new_bytes=len(stream)-cut, rejected_event=1, kept_event=1)


def trial(job, *, stall=False, fence=False, token=False, pipeline=False, bounded=False, capacity=None):
    command, exe, word, pcm, sentinel = job
    padded = pcm + bytes(8960)
    if direct(exe, pcm) or not direct(exe, padded):
        return Counter()
    # Leave enough silence for the opposite word to have its own unambiguous callback.
    stream = padded + bytes(32000) + sentinel + bytes(8960)
    control = direct(exe, stream)
    if [w for w, _ in control] != [word, 3-word]:
        raise ValueError("Missing positive or opposite-word control")
    block = control[0][1]
    if not len(pcm) < (block+1)*1280 <= len(padded)+1280:
        raise ValueError("Unexpected recovery position")
    compare(command, stream, control)
    counts = Counter({f"k{word}": 1, "continuous": 1})
    if pipeline or bounded:
        counts.update(pipeline_trial(command, stream, exe, control, bounded, capacity))
        return counts
    if token:
        counts.update(input_trial(command, stream, exe, control))
        return counts
    if stall:
        counts.update(inflight(command, stream, exe, control, fence))
        return counts
    for offset, name in enumerate(("before", "after")):
        cut = (block+offset)*1280
        split = direct(exe, stream[:cut]) + [(w, b+cut//1280) for w, b in direct(exe, stream[cut:])]
        if [w for w, _ in split] != ([word] if offset else []) + [3-word]:
            raise ValueError(f"Unexpected reset control {split}")
        for mode in ("pause", "toggle", "restart", "scene"):
            compare(command, stream, control if mode == "scene" else split, "--"+mode, str(cut))
            counts[mode+"_"+name] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "native", "replay", "qemu-arm", "rootfs", "arm-lib"):
        parser.add_argument("--"+name, type=Path, required=name in ("root", "native", "replay"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--input-token", action="store_true", help="Check per-frame enqueue tokens")
    parser.add_argument("--pipeline", action="store_true", help="Check admission and delayed execution")
    parser.add_argument("--bounded", action="store_true", help="Pause a bounded downstream consumer")
    parser.add_argument("--depth", type=int, choices=(8, 12, 16), help="Ordinary slots excluding event reserve")
    parser.add_argument("--backlog", type=int, help="Ordinary 40 ms frames queued before the event (1-32)")
    parser.add_argument("--fence", action="store_true", help="Also check the paired callback session token")
    parser.add_argument("--inflight", action="store_true",
                        help="Stall first detection while switching and compare a quiescent handoff")
    args = parser.parse_args()
    capacity = None
    if args.depth is not None or args.backlog is not None:
        if not args.bounded or args.depth is None or args.backlog is None or not 1 <= args.backlog <= 32:
            parser.error("Use --bounded --depth N --backlog M with 1 <= M <= 32")
        capacity = args.depth, args.backlog
    if args.bounded and (args.pipeline or args.input_token or args.inflight or args.fence):
        parser.error("--bounded is a separate experiment")
    if args.pipeline and (args.input_token or args.inflight or args.fence):
        parser.error("--pipeline is a separate experiment")
    if args.input_token and (args.inflight or args.fence):
        parser.error("--input-token is a separate experiment")
    if args.fence and not args.inflight:
        parser.error("--fence requires --inflight")
    command = host.native_command(args.native, args.qemu_arm, args.rootfs, args.arm_lib)
    cases = list(pair.inputs(args.root).values())
    def identity():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.replay, args.native)]
    report = dict(binaries=identity(), inference=not args.dry_run)
    if not args.dry_run:
        sentinels = {w: next(p for label, p in cases[:20] if label == w) for w in (1, 2)}
        jobs = [(command, args.replay.resolve(), w, p, sentinels[3-w]) for w, p in cases if w]
        counts = Counter()
        with ThreadPoolExecutor(3) as pool:
            def evaluate(job):
                return trial(job, stall=args.inflight, fence=args.fence, token=args.input_token,
                             pipeline=args.pipeline, bounded=args.bounded, capacity=capacity)
            for row in pool.map(evaluate, jobs):
                counts.update(row)
        if (counts["k1"], counts["k2"]) != (5, 10) or identity() != report["binaries"]:
            raise ValueError("Recovery set or binary changed")
        if capacity:
            size_key, = [key for key in counts if key.startswith("queue_size_")]
            if counts.pop(size_key) != 15:
                raise ValueError("Inconsistent queue size")
            report.update(depth=args.depth, backlog=args.backlog, queue_bytes=int(size_key.split("_")[-1]))
        report["checks"] = counts
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
