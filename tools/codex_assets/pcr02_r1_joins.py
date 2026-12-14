"""Test a K1 gap limit against same-phase K2 joins and intact K1 speech."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_longpair import negatives, load
    from .pcr02_r1_boundary import bounds, a
    from .pcr02_r1_tempo import transform, RATES
else:
    from pcr02_r1_longpair import negatives, load
    from pcr02_r1_boundary import bounds, a
    from pcr02_r1_tempo import transform, RATES

GAPS = (0, 90, 180, 300, 600)


def join(prefix, clip, gap):
    if gap not in GAPS and gap is not None:
        raise ValueError("Unknown gap")
    prior = bytes(len(prefix) + 900*32) if gap is None else (
        bytes((900-gap)*32) + prefix + bytes(gap*32))
    return prior + clip + bytes(280*32), len(prior)//2


def cases(root, ffmpeg, focus=False):
    clean, scenes = load(root)
    greetings = negatives(root, greetings_only=True, prior_only=focus)
    for speaker, prefix in enumerate(greetings):
        for index, (key, (word, clip)) in enumerate(clean.items()):
            if word != 2:
                continue
            for style, target in (("clean", clip), ("far", scenes["far_motor"][key])):
                for gap in ((0, 90) if focus else (None, *GAPS)):
                    pcm, start = join(prefix, target, gap)
                    for ms in range(30 if focus else 1):
                        onset = start + ms*16
                        yield style, speaker, index, gap, bytes(ms*32)+pcm, onset, onset + len(target)//2
    for group, index, word, clip, verdict in a.reviewed(root):
        if word != 1:
            continue
        if focus and (group, index) not in (("voxcpm", 0), ("cosy", 3)):
            continue
        for rate in RATES:
            audio = transform(clip, rate, ffmpeg)
            for ms in (range(30) if focus else (0, 10, 20)):
                start = 16*(600+ms)
                yield ("k1", verdict, (group, index, ms), rate,
                       bytes(2*start) + audio + bytes(280*32), start, start + len(audio)//2)


def outcome(events, start, stop, word):
    if not events:
        return "miss"
    if len(events) > 1:
        return "multiple"
    w, first, last = events[0]
    if w == 1 and first <= start < last:
        return "cross"
    if w == word and start < first <= stop and last <= stop + 4800:
        return "hit"
    return "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate", "ffmpeg"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--focus", action="store_true",
                        help="Scan 30 phases on the original greeting and two K1 risk clips")
    args = parser.parse_args()
    paths = (args.baseline, args.candidate)
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (*paths, args.ffmpeg)]
    binaries = hashes()
    if binaries[0] == binaries[1]:
        parser.error("Need distinct builds")
    digest = sha256()
    totals, speakers, by_status = defaultdict(Counter), defaultdict(set), defaultdict(Counter)
    changes = Counter()
    def evaluate(job):
        style, speaker, index, gap, pcm, start, stop = job
        key = f"{style}/{gap}"
        labels = []
        events = []
        if not args.dry_run:
            for path in paths:
                ids, proc = a.run(path, pcm)
                if b" pack=49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49 " not in proc.stderr:
                    raise ValueError("Unexpected word pack")
                trace = bounds(proc, ids)
                events.append(trace)
                labels.append(outcome(trace, start, stop, 1 if style == "k1" else 2))
        return (key, speaker, index, "/".join(labels) or "planned",
                len(events) == 2 and events[0] != events[1], sha256(pcm).digest())

    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, speaker, index, pair, changed, signature in pool.map(
                evaluate, cases(args.root, args.ffmpeg, args.focus)):
            digest.update(signature)
            totals[key][pair] += 1
            if key.startswith("k1/"):
                by_status[speaker][pair] += 1
                if changed:
                    changes[str(index[:2])] += 1
            else:
                if pair.startswith("cross/"):
                    speakers[key+"/base"].add(speaker)
                if pair.endswith("/cross"):
                    speakers[key+"/candidate"].add(speaker)
    if binaries != hashes():
        raise ValueError("Executable changed")
    print(json.dumps(dict(binaries=binaries, ordered_pcm=digest.hexdigest(), dry_run=args.dry_run, focus=args.focus,
                          paired=totals, k1_review=by_status, k1_trace_changes=changes,
                          cross_speakers={k: len(v) for k, v in speakers.items()}), sort_keys=True))


if __name__ == "__main__":
    main()
