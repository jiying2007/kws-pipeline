"""Compare two research decoders on matched clips without changing labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_paths import reviewed, greedy, frames, WORDS
    from .pcr02_r1_soak import load, assemble, score
    from .pcr02_qivw_pair import parse_replay
else:
    from pcr02_r1_paths import reviewed, greedy, frames, WORDS
    from pcr02_r1_soak import load, assemble, score
    from pcr02_qivw_pair import parse_replay


def trace(rows, label):
    peaks = greedy(rows)
    expected = sorted(set(WORDS[label]))
    return [dict(frame=i, token=t, above_blank=round(rows[i][t]-rows[i][0], 3),
                 deficits={str(v): round(rows[i][t]-rows[i][v], 3) for v in expected if v != t})
            for i, t in peaks]


def classify_pair(label, before, after):
    if not label:
        return dict(negative=1, baseline_trigger=int(bool(before)), candidate_trigger=int(bool(after)),
                    added=int(not before and bool(after)), removed=int(bool(before) and not after),
                    extra_events=len(after)-len(before))
    old, new = before == [label], after == [label]
    return dict(positive=1, baseline_hit=int(old), candidate_hit=int(new),
                lost=int(old and not new), gained=int(new and not old),
                candidate_wrong_or_multiple=int(bool(after) and not new))


def replay(path, data):
    return subprocess.run([path], input=data, capture_output=True, check=True, timeout=30)


def phases(cases, programs):
    def compare(job):
        (name, index, label, pcm, verdict), offset = job
        data = bytes(32 * (600 + offset)) + pcm + bytes(8000)
        results = [replay(p, data) for p in programs]
        ids = [parse_replay(r, data) for r in results]
        return (name, index, label, verdict, offset, ids, results[0].stdout != results[1].stdout)

    counts = {k: Counter() for k in (0, 1, 2)}
    changes = []
    with ThreadPoolExecutor(4) as pool:
        jobs = ((case, offset) for case in cases for offset in range(30))
        for name, index, label, verdict, offset, ids, changed in pool.map(compare, jobs):
            counts[label or 0].update(classify_pair(label, *ids))
            if changed:
                changes.append([name, index, label, verdict, offset, ids])
    return dict(counts=counts, changed=changes)


def diagnose(cases, programs, root):
    groups, pcm = load(root / "himia-hardneg-20260928")
    positive = [row for row in cases if row[2]]
    data, targets = assemble([pcm[n] for names in groups.values() for n in names],
                             [(row[2], row[3]) for row in positive])

    def inspect(i):
        word, start, stop = targets[i]
        left = start // 1920 * 1920 - 96000
        if left < 0 or stop + 16000 > len(data)//2:
            raise ValueError("Insufficient context")
        audio = data[left*2:(stop+16000)*2]
        results = [replay(p, audio) for p in programs]
        pair = [score(r, len(audio)//2, [(word, start-left, stop-left)], require_control=False)
                for r in results]
        rows = frames(results[0].stderr, len(audio)//2)
        segment = [row for j, row in enumerate(rows)
                   if start-left < 720 + j*480 <= stop-left+4800]
        name, index, _, _, verdict = positive[i]
        detail = dict(probe=i, group=name, index=index, word=word, review=verdict,
                      peaks=trace(segment, word))
        return pair, detail

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(inspect, range(len(targets))))
    return dict(pcm=sha256(data).hexdigest(), controls=len(rows),
                missed=[[i for i, (pair, _) in enumerate(rows) if pair[j]["missed"]] for j in range(2)],
                extras=[sum(len(pair[j]["extras"]) for pair, _ in rows) for j in range(2)],
                details=[info for pair, info in rows if any(x["missed"] for x in pair)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phases", action="store_true", help="30 phase offsets per clip instead of local context")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    programs = [args.baseline.resolve(), args.candidate.resolve()]
    hashes = [sha256(p.read_bytes()).hexdigest() for p in programs]
    if hashes[0] == hashes[1]:
        parser.error("Need two decoder builds")
    cases = list(reviewed(args.root))
    if len(cases) != 130 or sum(bool(c[2]) for c in cases) != 70:
        raise ValueError("Unexpected development set")
    report = dict(binaries=hashes, cases=len(cases), phases=args.phases)
    if not args.dry_run:
        report.update(phases(cases, programs) if args.phases else diagnose(cases, programs, args.root))
    if hashes != [sha256(p.read_bytes()).hexdigest() for p in programs]:
        raise ValueError("Replay changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
