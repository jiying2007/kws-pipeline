"""Host-only R1 + R4 1212 K2 scheduling probe on a common 640-sample clock."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.codex_assets import pcr02_r4_pair as pair, pcr02_r1_stream as streams


@dataclass(frozen=True)
class Event:
    first: int
    end: int
    word: int
    ready: int
    arm: str


def block(sample, total):
    return min((sample + 639) // 640 * 640, total)


def primary(program, pcm):
    run = subprocess.run([program.resolve()], input=pcm, capture_output=True, check=True, timeout=300)
    ids = pair.parse_replay(run, pcm)
    bounds = [list(map(int, line.split()[1:])) for line in run.stderr.splitlines()
              if line.startswith(b"R1_BOUNDS ")]
    if len(bounds) != len(ids):
        raise ValueError("Use a TRACE-enabled R1 build")
    result = []
    for raw, expected, (word, start, stop) in zip(run.stdout.splitlines(), ids, bounds):
        end = json.loads(raw)["end_sample"]
        if expected != word or not 0 <= start <= stop or end != 720 + stop * 480:
            raise ValueError("Invalid R1 trace")
        result.append(Event(720 + start * 480, end, word, block(end, len(pcm)//2), "r1"))
    return result


def supplemental(bridge, runner, pcm):
    import numpy as np
    features = bridge.features(pcm)
    scores = np.ascontiguousarray(pair.npu_ptq.replay(runner, features), dtype=np.float32)
    if scores.shape != (len(features), 5):
        raise ValueError("Unexpected logits")
    ids = np.empty(len(scores), dtype=np.uint8)
    starts = np.empty(len(scores), dtype=np.uint32)
    decode = bridge.lib.r4_decode_bounds
    decode.argtypes = (*bridge.lib.r4_decode.argtypes, np.ctypeslib.ndpointer(
        dtype=np.uint32, flags=("C_CONTIGUOUS", "ALIGNED")))
    if decode(scores, len(scores), ids, starts):
        raise ValueError("Invalid CTC output")
    events = []
    for i in np.flatnonzero(ids == 2):
        frame = int(i)
        start = int(starts[i])
        if not 0 <= start < frame:
            raise ValueError("Invalid CTC onset")
        # R4 outputs become available in pairs. An odd final window is
        # emitted only at EOF, when the incomplete pair is padded.
        total = len(pcm) // 2
        ready = block(720 + 640 * (frame // 2), total)
        events.append(Event(400 + 320 * start, 400 + 320 * frame, 2, ready, "r4"))
    return events


def merge(r1, r4, total, delay):
    # Replay a timer per auxiliary proposal. No primary event is held back.
    ticks = [(e.ready, 0, e) for e in r1]
    ticks.extend((e.ready + delay, 1, e) for e in r4 if e.word == 2)
    out = []
    last_r1 = last_aux = 0
    for now, aux, event in sorted(ticks, key=lambda x: x[:2]):
        if now > total:
            continue
        if aux:
            if event.first <= max(last_r1, last_aux):
                continue
            last_aux = event.end
        else:
            last_r1 = event.end
            if event.word == 2 and event.first <= last_aux:
                continue
        out.append(Event(event.first, event.end, event.word, now, event.arm))
    return out


def assess(events, targets):
    hits = {}
    extras = Counter()
    for event in events:
        for index, word, start, stop in targets:
            if (index not in hits and word == event.word and start < event.first <= stop
                    and event.end <= stop + 4800):
                hits[index] = event
                break
        else:
            extras[event.arm] += 1
    return hits, extras


def bounded(r4):
    # Development hypothesis only. Peak spacing is not acoustic duration.
    return [e for e in r4 if 4800 <= e.end - e.first <= 19200]


def compare(clips, r1, r4):
    targets = []
    total = 0
    for idx, (word, data) in enumerate(clips):
        start = total
        total += len(data)//2
        if word:
            targets.append((idx, word, start, total))
    base, _ = assess(r1, targets)
    limited = bounded(r4)
    results = {}
    for key, events in (("base", r1), ("instant", merge(r1, r4, total, 0)),
                        ("wait240", merge(r1, r4, total, 3840)),
                        ("span", merge(r1, limited, total, 0)),
                        ("span240", merge(r1, limited, total, 3840)),
                        ("span480", merge(r1, limited, total, 7680))):
        hits, more = assess(events, targets)
        both = hits.keys() & base.keys()
        results[key] = Counter(targets=len(targets), matched=len(hits),
                               k2=sum(e.word == 2 for e in hits.values()),
                               gained=len(hits.keys() - base.keys()), lost=len(base.keys() - hits.keys()),
                               extra=sum(more.values()), aux_extra=more["r4"],
                               slower=sum(hits[i].ready > base[i].ready for i in both),
                               faster=sum(hits[i].ready < base[i].ready for i in both),
                               suppressed=len(r1)-sum(e.arm == "r1" for e in events),
                               strict=int(len(clips) == 1 and len(hits) == len(targets) and not more))
    return results


def cases(root, mode, data):
    if mode == "streams":
        yield from streams.datasets(root)
        yield from streams.shuffled_datasets(root, 4)
        yield from streams.repeated_datasets(root)
    elif mode == "scene-streams":
        grouped = defaultdict(list)
        for scene, role, word, pcm in data:
            grouped[(scene, role)].append((word, pcm))
        for (scene, role), clips in grouped.items():
            for order in (clips, clips[::-1]):
                yield role + "_" + scene, order
    elif mode == "motor":
        for scene, role, word, pcm in data:
            if scene == "far_motor":
                for ms in range(30):
                    yield role, [(word, bytes(32 * (600+ms)) + pcm + bytes(8000))]
    else:
        for scene, role, word, pcm in data + pair.transfer(root) + pair.near_offsets(root):
            group = role + ("_original" if scene == "original" else "")
            yield group + ("_positive" if word else "_negative"), [(word, pcm)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bridge", "replay"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=("isolated", "streams", "motor", "scene-streams"), default="isolated")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    refs, data = pair.prepare(args.root)
    jobs = list(cases(args.root, args.mode, data))
    if args.dry_run:
        print(json.dumps(dict(jobs=len(jobs), inference=False)))
        return
    bridge = pair.Bridge(args.bridge)
    runner = pair.controls(args.root, refs, bridge)["1212"]
    results = defaultdict(lambda: defaultdict(Counter))
    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(primary, args.replay, b"".join(p for _, p in clips)) for _, clips in jobs]
        for (group, clips), task in zip(jobs, tasks):
            aux = supplemental(bridge, runner, b"".join(p for _, p in clips))
            for arm, stats in compare(clips, task.result(), aux).items():
                results[group][arm].update(stats)
    print(json.dumps(dict(jobs=len(jobs), results=results,
                          bridge=pair.npu_pair.sha(args.bridge.read_bytes()),
                          replay=pair.npu_pair.sha(args.replay.read_bytes())), sort_keys=True))


if __name__ == "__main__":
    main()
