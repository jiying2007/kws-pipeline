"""Compare alternating and simultaneous negative speech on a Linux host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_qivw_pair import parse_replay
    from .pcr02_r1_soak import development_clips, load, run
else:
    from pcr02_qivw_pair import parse_replay
    from pcr02_r1_soak import development_clips, load, run


def pairs(groups):
    ordered = [(speaker, name) for speaker, names in groups.items() for name in names]
    half = len(ordered) // 2
    if not half or len(ordered) % 2 or len({n for _, n in ordered}) != len(ordered):
        raise ValueError("Expected an even number of distinct clips")
    result = []
    for (a, left), (b, right) in zip(ordered[:half], ordered[half:]):
        if a == b:
            raise ValueError("Expected distinct speakers")
        result.append((left, right))
    return result


def render(order, pcm, overlap):
    import numpy as np
    data = bytearray()
    for left, right in order:
        a, b = (np.frombuffer(pcm[name], dtype="<i2").astype(np.int32) for name in (left, right))
        if not len(a) or not len(b):
            raise ValueError("Empty audio")
        if overlap:
            if len(a) < len(b):
                a, b = b, a
            a[:len(b)] += b
            data.extend((a // 2).astype("<i2").tobytes())
        else:
            for x in (a, b):
                data.extend((x // 2).astype("<i2").tobytes())
    return data


def controls(groups, pcm, probes, mixed):
    import numpy as np
    data, targets = bytearray(), []
    for names in groups.values():
        if len(names) < len(probes) or not probes:
            raise ValueError("Insufficient control coverage")
        for i, (word, voice) in enumerate(probes):
            name = names[(i + 1) * len(names) // (len(probes) + 1)]
            x, y = (np.frombuffer(src, dtype="<i2") for src in (voice, pcm[name]))
            block = np.zeros(max(len(x), len(y)), dtype=np.int32)
            block[:len(x)] = x
            if mixed:
                block[:len(y)] += y
            start = len(data) // 2
            targets.append((word, start, start + len(x)))
            data.extend((block // 2).astype("<i2").tobytes())
            data.extend(bytes(16000))  # 500 ms guard without resetting the engine
    return data, targets


def transitions(targets, clean, mixed):
    misses = [set(report["missed"]) for report in (clean, mixed)]
    rows = {w: dict(both=0, lost=0, gained=0, neither=0) for w in (1, 2)}
    for i, (word, _, _) in enumerate(targets):
        key = (("both", "lost"), ("gained", "neither"))[i in misses[0]][i in misses[1]]
        rows[word][key] += 1
    return rows


def offsets(exe, data, zero):
    result = subprocess.run([exe], input=data, capture_output=True, check=True, timeout=30)
    words = parse_replay(result, data)
    return [(word, json.loads(line)["end_sample"] - zero)
            for word, line in zip(words, result.stdout.splitlines())]


def isolate(exe, order, pcm, ends):
    """Keep the absolute feature phase and preserve the longer speaker's tail."""
    rows = []
    start = 0
    for i, (a, b) in enumerate(order):
        size = max(len(pcm[a]), len(pcm[b]))
        stop = start + size // 2
        for end in ends:
            if not start < end <= stop:
                continue
            row = dict(index=i, end=end, offset=end-start, phase=start % 480)
            blocks = {}
            for mode in ("left", "right", "both"):
                clips = {a: pcm[a] if mode != "right" else bytes(len(pcm[a])),
                         b: pcm[b] if mode != "left" else bytes(len(pcm[b]))}
                blocks[mode] = render([(a, b)], clips, True)
                found = []
                for shift in range(30):
                    prefix = start % 480 + shift * 16
                    data = bytes(prefix * 2) + blocks[mode] + bytes(16000)
                    found.extend((shift, word, pos) for word, pos in offsets(exe, data, prefix))
                row[mode] = found
            context = {}
            block = blocks["both"]
            following = render(order[i+1:i+2], pcm, True)
            for count in (1, 2, 4):
                previous = render(order[max(0, i-count):i], pcm, True)
                origin = start - len(previous)//2
                prefix = origin % 480
                for mode, before, current, after in (
                        ("full", previous, block, following),
                        ("no_prior", bytes(len(previous)), block, following),
                        ("no_next", previous, block, bytes(len(following))),
                        ("left", previous, blocks["left"], following),
                        ("right", previous, blocks["right"], following)):
                    data = bytes(prefix*2) + before + current + after
                    context[f"{count}_{mode}"] = offsets(exe, data, prefix + end - origin)
            row["context"] = context
            rows.append(row)
        start = stop
    if len(rows) != len(ends):
        raise ValueError("Unmapped callback")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--controls", action="store_true", help="Matched wake probes with and without speech interference")
    mode_group.add_argument("--isolate", type=int, nargs="+", metavar="END",
                            help="Recheck overlap event end samples at 30 phase offsets")
    args = parser.parse_args()
    exe = args.replay.resolve()
    binary = sha256(exe.read_bytes()).hexdigest()
    groups, pcm = load(args.root / "himia-hardneg-20260928")
    order = pairs(groups)
    if (len(groups), len(order)) != (15, 3503):
        raise ValueError("Unexpected speaker or pair count")
    report = dict(binary=binary, pairs=len(order), speakers=len(groups))
    if args.isolate:
        if any(n <= 0 for n in args.isolate) or len(set(args.isolate)) != len(args.isolate):
            parser.error("Expected distinct positive end samples")
        if not args.dry_run:
            report["cases"] = isolate(exe, order, pcm, args.isolate)
            if sha256(exe.read_bytes()).hexdigest() != binary:
                raise ValueError("Changed replay")
        print(json.dumps(report, sort_keys=True))
        return
    jobs = {}
    modes = ("clean", "mixed") if args.controls else ("serial", "overlap")
    if args.controls:
        probes = [(w, x) for w, x in development_clips(args.root) if w]
        report.pop("pairs")
        report["sources"] = len(probes)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for mode in modes:
            if args.controls:
                data, targets = controls(groups, pcm, probes, mode == "mixed")
                if mode == "clean":
                    control_targets = targets
                elif targets != control_targets:
                    raise ValueError("Changed control positions")
            else:
                data, targets = render(order, pcm, mode == "overlap"), []
            report[mode] = dict(samples=len(data)//2, pcm=sha256(data).hexdigest())
            if not args.dry_run:
                jobs[mode] = pool.submit(run, exe, data, targets)
        for mode, job in jobs.items():
            report[mode].update(job.result())
    if jobs and report[modes[0]]["identity"] != report[modes[1]]["identity"]:
        raise ValueError("Changed model or pack")
    if jobs and args.controls:
        report["transitions"] = transitions(control_targets, report["clean"], report["mixed"])
    if sha256(exe.read_bytes()).hexdigest() != binary:
        raise ValueError("Changed replay")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
