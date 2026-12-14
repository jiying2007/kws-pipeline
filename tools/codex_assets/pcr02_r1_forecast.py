"""Offline only: compare real continuations with a discarded zero-input branch."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_delivery_clock as clock
else:
    import pcr02_r1_delivery_clock as clock


CROSSED = (16, 18, 24, 28, 32, 34)
BLOCK = 640


def compare(events, trial, cut):
    """Compare the first future callback, leaving past callbacks untouched."""
    prior = [e for e in events if e[1] <= cut]
    if [e for e in trial if e[1] <= cut] != prior:
        raise ValueError("Changed submitted prefix")
    future, branch = events[len(prior):], trial[len(prior):]
    if not branch:
        return "none", None
    if len(branch) > 1:
        return "multiple", None
    if not future:
        return "new", None
    if future[0][0] != branch[0][0]:
        return "changed_word", None
    if future[0][1] != branch[0][1]:
        return "shifted", future[0][1] - cut
    return "same", future[0][1] - cut


def cuts(endpoint):
    last = endpoint // BLOCK * BLOCK
    if last < 5 * BLOCK:
        raise ValueError("Short clip")
    return range(last - 4 * BLOCK, last + 1, BLOCK)


def forecast(exe, pcm, endpoint, *, sweep=False, blocks=4):
    def run(x):
        return clock.audit.replay(exe, clock.audit.PACK, x)[1]
    events = run(pcm)
    trials = []
    positions = range(BLOCK, endpoint+1, BLOCK) if sweep else cuts(endpoint)
    for cut in positions:
        if any(end <= cut for _, end in events):
            break
        trial = run(pcm[:2*cut] + bytes(2*blocks*BLOCK))
        outcome, lead = compare(events, trial, cut)
        if trial:
            trials.append([cut, trial, outcome, lead])
    return events, trials


def pending_trials(exe, pcm, cut_bytes, blocks):
    def run(x):
        return clock.audit.replay(exe, clock.audit.PACK, x)[1]
    observed = run(pcm)
    if not observed or cut_bytes % (2*BLOCK) or cut_bytes <= 8*BLOCK:
        raise ValueError("Missing pending control")
    trials = []
    for cut in range(cut_bytes//2 - 4*BLOCK, observed[-1][1], BLOCK):
        trial = run(pcm[:2*cut] + bytes(2*blocks*BLOCK))
        outcome, lead = compare(observed, trial, cut)
        if outcome != "none":
            trials.append([cut, trial[-1], outcome, lead])
    return dict(last=observed[-1], trials=trials)


def rooms(root):
    field = clock.field
    cases = field.inputs(root / "audio", (root / "manifest.jsonl").read_text().splitlines())
    for key, (kind, label, path, n) in sorted(cases.items()):
        if kind != "development" or label not in (0, 1):
            raise ValueError("Expected matched development rooms")
        if label:
            continue
        buf = BytesIO()
        field.stream(path, key, buf)
        pcm = buf.getvalue()
        if n <= 4000 or pcm[-8000:] != bytes(8000):
            raise ValueError("Expected the 250 ms room suffix")
        yield key, pcm, n-4000


def crossed(exe, clips, dry_run, blocks):
    targets, (stream,) = clock.joined(clips, 0)
    if sha256(stream).hexdigest() != "e239817c18d0b217974bce70bbf5d3357698b91257e26cf8545bf4746604b842":
        raise ValueError("Changed development stream")
    tails = [pcm[:9600] for _, pcm in clips]
    if len(tails) != 130 or any(len(p) != 9600 for p in tails):
        raise ValueError("Incomplete continuation set")
    results = {}
    for i in CROSSED:
        word, start, stop = targets[i]
        left = start//1920*1920 - 96000
        if word != 1 or left < 0 or targets[i+1][1] != stop:
            raise ValueError("Invalid cross-boundary control")
        prefix = stream[2*left:2*stop]
        if dry_run:
            continue

        def run(tail):
            result, events = clock.audit.replay(exe, clock.audit.PACK, prefix + tail)
            rows = [tuple(map(int, line.split()[1:])) for line in result.stderr.splitlines()
                    if line.startswith(b"R1_BOUNDS ")]
            if [k for k, _, _ in rows] != [k for k, _ in events]:
                raise ValueError("Missing peak trace")
            return [(k, a*480+720+left-stop, z*480+720+left-stop, end+left-stop)
                    for (k, a, z), (_, end) in zip(rows, events) if end+left > start]

        cut = len(prefix)//(2*BLOCK)*BLOCK
        branch = clock.audit.replay(exe, clock.audit.PACK, prefix[:2*cut]+bytes(2*blocks*BLOCK))[1]
        with ThreadPoolExecutor(3) as pool:
            replaced = Counter(json.dumps(row) for row in pool.map(run, tails))
        results[i] = dict(original=run(stream[2*stop:2*stop+9600]), silent=run(bytes(9600)),
                          truncated=run(b""), replaced=replaced, cut=cut+left-stop,
                          forecast=[(k, end+left-stop) for k, end in branch if end > cut])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--blocks", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--sweep", action="store_true", help="Check every complete pre-tail block in negatives")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rooms", action="store_true", help="Use a matched room bundle as root")
    mode.add_argument("--crossed", action="store_true", help="Substitute tails at six K1 boundaries")
    mode.add_argument("--pending", action="store_true", help="Check the seven pending controls")
    args = parser.parse_args()
    if args.sweep and (args.crossed or args.pending):
        parser.error("--sweep requires negatives")
    exe = args.replay.resolve()
    binary = sha256(exe.read_bytes()).hexdigest()
    if args.crossed or args.pending:
        if args.pending:
            results = {i: None if args.dry_run else pending_trials(exe, pcm, cut, args.blocks)
                       for i, pcm, cut, _ in clock.pending.cases(args.root)}
        else:
            results = crossed(exe, clock.pending.development_clips(args.root), args.dry_run, args.blocks)
        if binary != sha256(exe.read_bytes()).hexdigest():
            raise ValueError("Changed replay")
        print(json.dumps(dict(binary=binary, results=results, blocks=args.blocks,
                              dry_run=args.dry_run), sort_keys=True))
        return
    if args.rooms:
        jobs = rooms(args.root)
    else:
        clips = clock.pending.development_clips(args.root)
        jobs = ((i, pcm+bytes(8000), len(pcm)//2) for i, (label, pcm) in enumerate(clips)
                if not args.sweep or not label)
    digest, results, counts = sha256(), [], Counter()
    def run(job):
        key, pcm, endpoint = job
        signature = sha256(pcm).digest()
        return key, signature, None if args.dry_run else forecast(
            exe, pcm, endpoint, sweep=args.sweep, blocks=args.blocks)
    with ThreadPoolExecutor(3) as pool:
        for key, signature, result in pool.map(run, jobs):
            digest.update(signature)
            counts["files"] += 1
            if result is None:
                continue
            events, trials = result
            counts["observed"] += bool(events)
            if trials:
                counts[trials[0][2]] += 1
                results.append([key, events, trials])
    if not counts["files"] or binary != sha256(exe.read_bytes()).hexdigest():
        raise ValueError("Empty run or changed replay")
    print(json.dumps(dict(binary=binary, inputs=digest.hexdigest(), counts=counts, sweep=args.sweep,
                          blocks=args.blocks,
                          results=results, dry_run=args.dry_run), sort_keys=True))


if __name__ == "__main__":
    main()
