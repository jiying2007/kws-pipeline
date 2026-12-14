"""Recheck fixed R negative events, their phase-aligned components and optional ASR tags."""
import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_partial as asr, pcr02_r1_stream as stream, pcr02_r1_weak_repeat as audit
else:
    import pcr02_r1_partial as asr
    import pcr02_r1_stream as stream
    import pcr02_r1_weak_repeat as audit


# End dependencies from R. These local windows cannot detect newly introduced
# events elsewhere. Always compare full negative-pair streams separately.
ANCHORS = {
    None: (12860880, 13828080, 38334000, 41739600, 43325040, 45187920, 46578000, 48028560, 54094320),
    61: (8609520, 35442000, 54640560, 83607600, 86280240, 88950480),
    6301: (1473840, 35550480, 37560240, 70973040, 88148400, 88509360, 92270160),
}


def windows(root):
    ids = {pcm: i for i, (_, pcm) in enumerate(stream.development_clips(root))}
    for seed, anchors in ANCHORS.items():
        _, clips = next(stream.negative_pairs(root, seed))
        audio = b"".join(x for _, x in clips)
        ends = list(accumulate(len(x)//2 for _, x in clips))
        for end in anchors:
            origin = end//1920*1920 - 96000
            stop = min(ends[-1], end+64000)
            if origin < ends[1] or stop < end+4800:
                raise ValueError("Unexpected negative stream")
            yield seed, end, origin, audio[2*origin:2*stop], clips, ends, ids


def isolated(pcm, start, stop):
    if not 0 <= start < stop <= len(pcm)//2:
        raise ValueError("Incomplete component")
    return bytes(start*2) + pcm[start*2:stop*2] + bytes(len(pcm)-2*stop)


def events(exe, pcm):
    result, callbacks = audit.replay(exe, audit.PACK, pcm)
    trace = [tuple(map(int, line.split()[1:])) for line in result.stderr.splitlines()
             if line.startswith(b"R1_BOUNDS ")]
    if len(trace) != len(callbacks):
        raise ValueError("Missing peak trace")
    rows = []
    for (word, a, b), (label, sample), line in zip(trace, callbacks, result.stdout.splitlines()):
        first, end = 720+480*a, 720+480*b
        if word != label or not 0 <= a <= b or end != json.loads(line)["end_sample"] or end > sample:
            raise ValueError("Inconsistent peak trace")
        rows.append((word, first, end))
    if len(rows) != len(callbacks):
        raise ValueError("Missing event")
    return rows


def phase_counts(pcm, programs, word):
    rows = []
    for ms in range(30):
        shifted = bytes(ms*32) + pcm
        rows.append([sum(k == word for k, _, _ in events(p, shifted)) for p in programs])
    return rows


def inspect(job, programs, recognizer, phases=False):
    seed, end, origin, pcm, clips, ends, ids = job
    before, after = (events(p, pcm) for p in programs)
    word = 1 if end == 12860880 else 2
    hit, = [a for k, a, b in before if k == word and b == end-origin]
    i, j = (bisect_left(ends, p) for p in (origin+hit, end))
    if i < 3 or ends[i-2] < origin or ends[j] > origin + len(pcm)//2:
        raise ValueError("Truncated review context")
    components = []
    for m in range(i, j+1):
        single = isolated(pcm, ends[m-1]-origin, ends[m]-origin)
        components.append(dict(index=ids[clips[m][1]], events=events(programs[0], single)))
    row = dict(seed=seed, end=end, word=word, components=components, pcm=sha256(pcm).hexdigest(),
               before=before, after=after, retained=any(k == word and b == end-origin for k, _, b in after))
    if recognizer:
        phrase = "你好小窝" if word == 1 else "小窝小窝"
        if hit < 16000:
            raise ValueError("Short review window")
        for key, start, stop in (("around", hit-16000, end-origin+4800),
                                 ("clips", ends[i-2]-origin, ends[j]-origin)):
            row[key] = phrase in asr.recognize(recognizer, pcm[2*start:2*stop])
        if phases and (row["around"] or row["clips"]):
            row["phase_events"] = phase_counts(pcm, programs, word)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--asr", action="store_true", help="Check for literal target in two offline transcripts")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--phases", action="store_true", help="Sweep 0..29 ms on literal ASR matches")
    args = parser.parse_args()
    if args.phases and not args.asr:
        parser.error("--phases requires --asr")
    recognizer = asr.recognizer(args.root) if args.asr else None
    programs = args.baseline, args.candidate

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in programs]

    binaries = hashes()
    if binaries[0] == binaries[1]:
        parser.error("Expected distinct binaries")
    jobs = list(windows(args.root))
    report = dict(binaries=binaries, count=len(jobs), dry_run=args.dry_run, asr=args.asr, phases=args.phases,
                  digest=sha256(b"".join(sha256(job[3]).digest() for job in jobs)).hexdigest())
    if not args.dry_run:
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(lambda job: inspect(job, programs, recognizer, args.phases), jobs))
        report.update(rows=rows, spans=Counter(len(row["components"]) for row in rows),
                      retained=sum(row["retained"] for row in rows))
    if hashes() != binaries:
        raise ValueError("Binary changed during evaluation")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
