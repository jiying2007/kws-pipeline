"""Host-only R1 experiment. Retry ambiguous decisions from an isolated PCM history."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_paths import WORDS, frames, greedy
    from .pcr02_r1_vote import match, datasets, development_clips, shuffled_datasets, repeated_datasets
    from .pcr02_r1_soak import score, load
    from .pcr02_r1_residual import join_cases, reviewed
else:
    from pcr02_r1_paths import WORDS, frames, greedy
    from pcr02_r1_vote import match, datasets, development_clips, shuffled_datasets, repeated_datasets
    from pcr02_r1_soak import score, load
    from pcr02_r1_residual import join_cases, reviewed


def run(exe, data):
    result = subprocess.run([exe], input=data, capture_output=True, check=True, timeout=180)
    score(result, len(data)//2, [], require_control=False)
    lines = result.stderr.splitlines()
    stats, = [dict(field.split(b"=", 1) for field in line.split())
              for line in lines if line.startswith(b"bytes=")]
    events = []
    for line in lines:
        if line.startswith(b"R1_BOUNDS "):
            k, a, b = map(int, line.split()[1:])
            events.append((720+480*b, k, 720+480*a, 0))
    return result.stderr, events, (stats[b"model"], stats[b"pack"]), int(stats[b"cpu_ns"])


def decisions(rows, events):
    actual = {e[0]: e for e in events}
    peaks = greedy(rows)
    counted = 0
    for i, (frame, token) in enumerate(peaks):
        end = 720 + frame*480
        row = rows[frame]
        path = peaks[max(0, i-3):i+1]
        ids = tuple(t for _, t in path)
        if end in actual:
            event = actual[end]
            counted += 1
            margin = row[2093] - max(v for k, v in row.items() if k != 2093)
            yield event, "check" if margin <= 1 or ids != WORDS[event[1]] else "direct"
        elif (ids[:3] == WORDS[2][:3] and len(ids) == 4 and token != 2093
              and frame - path[0][0] <= 40 and path[2][0] - path[1][0] <= 20
              and row[2093] > row[0] and row[token] - row[2093] <= 1):
            yield (end, 2, 720+480*path[0][0], 0), "rescue"
    if counted != len(events):
        raise ValueError("Missing primary peak")


def window(end, samples):
    # Stop at the next complete 40 ms callback after the primary decision.
    stop = ((end + 639)//640 + 1)*640
    if stop > samples:
        return None
    start = max(160, ((stop - 33600 + 319)//480)*480 + 160)
    return start, stop


def confirmed(events, start, proposal):
    end, word, first, _ = proposal
    return any(k == word and abs(start+b-end) <= 2400 and abs(start+a-first) <= 2400
               for b, k, a, _ in events)


def merge(output, event, action, ok):
    end, word, first, _ = event
    for key, candidates in output.items():
        if action == "rescue":
            if not ok or key == "confirm":
                continue
            if any(k == word and end - b < 24000 for b, k, _, _ in reversed(candidates)):
                continue
        if action == "check" and not ok and key != "rescue":
            continue
        # Preserve the SDK's own cooldown, including its reset semantics.
        # A later native event after a rescue counts even if it duplicates one.
        candidates.append(event)


def trial(exes, clips, strict=False):
    data = bytearray()
    targets = []
    for label, pcm in clips:
        start = len(data)//2
        data.extend(pcm)
        if label:
            targets.append((label, start, len(data)//2))
    samples = len(data)//2
    stderr, base, identity, _ = run(exes[0], data)
    rows = frames(stderr, samples)
    counts = Counter(targets=len(targets), samples=samples, frames=len(rows))
    output = {"confirm": [], "rescue": [], "both": []}
    for event, action in decisions(rows, base):
        bounds = window(event[0], samples)
        ok = action != "rescue"
        if action != "direct" and bounds:
            left, right = bounds
            _, local, check, cpu = run(exes[1], data[2*left:2*right])
            if identity != check:
                raise ValueError("Model or frontend changed")
            ok = confirmed(local, left, event)
            counts[action] += 1
            counts[action + "_yes"] += int(ok)
            counts["cpu_ns"] += cpu
            counts[action + "_cpu_ns"] += cpu
            counts[action + "_frames"] += (right-left-720)//480+1
            counts["retry_frames"] += (right-left-720)//480+1
            counts["over_40ms"] += int(cpu > 40000000)
            if strict and ok and action == "rescue":
                left += 160
                _, local, check, cpu = run(exes[1], data[2*left:2*right])
                if identity != check:
                    raise ValueError("Second retry identity changed")
                ok = confirmed(local, left, event)
                counts["second"] += 1
                counts["second_yes"] += int(ok)
                counts["second_cpu_ns"] += cpu
                counts["cpu_ns"] += cpu
                counts["retry_frames"] += (right-left-720)//480+1
                counts["over_40ms"] += int(cpu > 40000000)
        elif action != "direct":
            counts["short_tail"] += 1
        merge(output, event, action, ok)
    if not counts["rescue_yes"] and output["rescue"] != base:
        raise ValueError("Unconfirmed rescue affected primary events")
    baseline, extra = match(base, targets)
    counts.update(base=len(baseline), base_extra=extra)
    for key, events in output.items():
        hits, extra = match(events, targets)
        counts[key + "_hit"] += len(hits)
        counts[key + "_extra"] += extra
        counts[key + "_loss"] += len(baseline.keys()-hits.keys())
        counts[key + "_gain"] += len(hits.keys()-baseline.keys())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "trace", "retry"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=("phase", "standard", "order", "repeat", "negative", "joins"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Require another 10 ms shift for rescues")
    args = parser.parse_args()
    exes = (args.trace.resolve(), args.retry.resolve())
    digests = [sha256(p.read_bytes()).hexdigest() for p in exes]
    if args.mode == "phase":
        jobs = [(str(label), [(0, bytes((600+i)*32)), (label, pcm), (0, bytes(8000))])
                for label, pcm in development_clips(args.root) for i in range(30)]
    elif args.mode == "joins":
        cases = list(reviewed(args.root))
        if args.dry_run:
            print(json.dumps(dict(clips=len(cases), binaries=digests, inference=False)))
            return
        jobs = [(name + str(index), [(0, bytes(offset*32)),
                                     (2 if name == "development64" else 0, pcm), (0, bytes(8960))])
                for name, index, pairs in join_cases(exes[0], cases) for pcm, offset in pairs]
    elif args.mode == "negative":
        speakers, audio = load(args.root / "himia-hardneg-20260928")
        if len(speakers) != 15 or len(audio) != 7006:
            parser.error("Expected 15 speakers and 7006 negative recordings")
        jobs = [(i, [(0, audio[name]) for name in names]) for i, names in enumerate(speakers.values())]
    elif args.mode == "standard":
        jobs = list(datasets(args.root))
    elif args.mode == "order":
        jobs = list(shuffled_datasets(args.root, 8))
    else:
        jobs = list(repeated_datasets(args.root))
    print(json.dumps(dict(jobs=len(jobs), binaries=digests, strict=args.strict)), flush=True)
    if args.dry_run:
        return
    groups = {}
    with ThreadPoolExecutor(4) as pool:
        for i, ((key, _), result) in enumerate(zip(jobs, pool.map(lambda j: trial(exes, j[1], args.strict), jobs))):
            groups.setdefault(key if args.mode in ("phase", "joins") else args.mode, Counter()).update(result)
            if args.mode == "phase" and (result["rescue_gain"] or result["confirm_loss"]):
                print(json.dumps(dict(clip=i//30, phase=i%30, gain=result["rescue_gain"],
                                      loss=result["confirm_loss"])), flush=True)
    if [sha256(p.read_bytes()).hexdigest() for p in exes] != digests:
        raise ValueError("Replay changed")
    print(json.dumps(groups, sort_keys=True))


if __name__ == "__main__":
    main()
