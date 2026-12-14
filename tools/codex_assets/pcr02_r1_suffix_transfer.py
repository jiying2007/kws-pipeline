"""Cross all development sources with the same live speech suffixes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_speech_edges as edge
else:
    import pcr02_r1_speech_edges as edge


def batches(clips, edges, gap):
    for i, k, clip in clips:
        for phase in range(0, 30, 2):
            start = 9600 + phase*16
            prefix = bytes(2*start) + clip
            quiet = prefix + bytes(19200)
            yield i, k, phase, start, len(prefix)//2, quiet, [
                prefix + bytes(gap*32) + right[:19200-gap*32] for _, right in edges]


def report(rows):
    totals = defaultdict(Counter)
    affected = defaultdict(Counter)
    exceptions = []
    for i, k, phase, quiet, speech in rows:
        for j, state in enumerate(speech):
            totals[f"K{k}"][quiet + "/" + state] += 1
            if state != quiet or state not in ("hit", "miss", "quiet"):
                affected[str(i)][quiet + "/" + state] += 1
                exceptions.append([i, phase, j, quiet, state])
    return dict(totals=totals, affected=affected, exceptions=exceptions)


def terminal(frames, anchor):
    """Best WO lead over all rivals around the control event's last frame."""
    if not 0 <= anchor < len(frames):
        raise ValueError("Invalid control frame")
    def measure(t):
        row = frames[t]
        rival = min((i for i in row if i != 2093), key=lambda i: (-row[i], i))
        return row[2093] - row[rival], t - anchor, rival
    return max((measure(t) for t in range(max(0, anchor-2), min(len(frames), anchor+3))),
               key=lambda v: v[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Check peak trace on hit-to-miss pairs")
    parser.add_argument("--source", type=int, action="append", help="Limit to development indices")
    parser.add_argument("--gap-ms", type=int, choices=(0, 90), default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    groups, pcm = edge.load(args.root / "himia-hardneg-20260928")
    edges = [edge.excerpts(groups[s], pcm) for s in sorted(groups)]
    del pcm
    if len(edges) != 15 or len({right for _, right in edges}) != 15:
        raise ValueError("Unexpected suffix coverage")
    clips = edge.cross.sources(args.root)
    if args.source:
        clips = [c for c in clips if c[0] in args.source]
        if len(clips) != len(args.source):
            parser.error("Unknown or repeated source")
    identity = sha256(args.replay.read_bytes()).hexdigest()
    trace_digest = sha256(args.trace.read_bytes()).hexdigest() if args.trace else None
    rows = edge.cross.rows
    model = rows.identity(rows.PHASE_GUARD)

    def run(batch):
        i, k, phase, start, stop, quiet, speech = batch
        outcomes, observations, details = [], [], []
        for data in [quiet, *speech]:
            proc, events = rows.early.clock.audit.replay(args.replay, model, data)
            bounds = rows.early.trace(proc)
            outcomes.append(edge.classify(k, start, stop, events, bounds))
            observations.append((proc.stdout, events, bounds))
        if args.trace and outcomes[0] == "hit" and "miss" in outcomes:
            anchor = observations[0][2][0][2]
            for idx, data in enumerate([quiet, *speech]):
                if idx and outcomes[idx] != "miss":
                    continue
                proc, events = rows.early.clock.audit.replay(args.trace, model, data)
                if observations[idx] != (proc.stdout, events, rows.early.trace(proc)):
                    raise ValueError("Trace altered replay")
                frames = edge.cross.frames(proc.stderr, len(data)//2)
                peaks = [(t-anchor, token) for t, token in edge.cross.greedy(frames)
                         if anchor-20 <= t <= anchor+2]
                details.append([i, phase, idx-1, anchor, *terminal(frames, anchor), peaks])
        return (i, k, phase, outcomes[0], outcomes[1:]), details

    digest = sha256()
    jobs = batches(clips, edges, args.gap_ms)
    results, details = [], []
    count = 0
    with ThreadPoolExecutor(4) as pool:
        while chunk := list(islice(jobs, 12)):
            for *_, quiet, speech in chunk:
                for data in [quiet, *speech]:
                    digest.update(sha256(data).digest())
                    count += 1
            if not args.dry_run:
                for row, trace in pool.map(run, chunk):
                    results.append(row)
                    details.extend(trace)
    if args.trace and sha256(args.trace.read_bytes()).hexdigest() != trace_digest:
        raise ValueError("Trace changed")
    if count != len(clips)*240 or sha256(args.replay.read_bytes()).hexdigest() != identity:
        raise ValueError("Coverage or replay changed")
    print(json.dumps(dict(replay=identity, inputs=digest.hexdigest(), gap_ms=args.gap_ms,
                          planned=count, dry_run=args.dry_run, sources=[c[0] for c in clips],
                          trace=trace_digest, terminal=details, **report(results)), sort_keys=True))


if __name__ == "__main__":
    main()
