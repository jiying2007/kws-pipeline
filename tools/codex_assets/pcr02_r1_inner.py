"""Measure K2 first-WO changes against fixed baseline on source-paired scenes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_boundary import a, bounds
    from .pcr02_r1_rhythm import quiet_cut
else:
    from pcr02_r1_boundary import a, bounds
    from pcr02_r1_rhythm import quiet_cut


def splices(root, compact=False):
    """Sensitivity only. Energy cuts do not certify actual word boundaries."""
    clean, _ = a.load(root)
    raw = root / "software-closure-20260928/qwen-competitor-pilot/manifest.jsonl"
    rows = list(map(json.loads, raw.read_bytes().splitlines()))
    for group, i, word, prefix, verdict in a.reviewed(root):
        if group != "near-words" or verdict != "accepted":
            continue
        if word or rows[i]["text"] != "你好小吴":
            raise ValueError("Unexpected competing phrase")
        lead = prefix[quiet_cut(prefix):]
        for j, (label, clip) in enumerate(clean.values()):
            if label == 2:
                tail = clip[quiet_cut(clip):]
                if compact:
                    for ms in (60, 120):
                        yield "trim"+str(ms), f"{i}-{j}", 0, trim_join(lead, tail, ms)
                else:
                    for ms in (0, 90):
                        yield "splice"+str(ms), f"{i}-{j}", 0, lead + bytes(ms*32) + tail


def repeats(root):
    """Repeat only the end of the first half. No verified transcript after cutting."""
    clean, _ = a.load(root)
    for i, (label, clip) in enumerate(clean.values()):
        if label != 2:
            continue
        first = clip[:quiet_cut(clip)]
        for tail in (240, 360, 480):
            for gap in (0, 90):
                if len(first) <= tail*32:
                    raise ValueError("Tail exceeds first half")
                yield "repeat"+str(tail), f"{i}-{gap}", 0, first + bytes(gap*32) + first[-tail*32:]


def trim_join(lead, tail, ms):
    # Shorten both sides equally. This may also remove speech.
    width = 16 * ms
    if width <= 0 or width >= min(len(lead), len(tail)):
        raise ValueError("Invalid trim")
    return lead[:-width] + tail[width:]


def clips(root, cross):
    if cross:
        _, cases = a.prepare(root, 0, cross_k2=True)
        for i, j, word, views in cases:
            yield "diagonal" if i == j else "cross", i, word, views["room_motor"]
    else:
        for group, i, word, pcm, verdict in a.reviewed(root):
            yield verdict + "/" + group, i, word, pcm
        clean, scenes = a.load(root)
        for i, (key, (word, _)) in enumerate(clean.items()):
            if word != 2:
                yield "far", i, word, scenes["far_motor"][key]


def measure(label, old, new):
    counts = a.compare(label, [e[0] for e in old], [e[0] for e in new])
    counts["trace_changed"] = int(old != new)
    counts["new_k2"] = int(any(e[0] == 2 and e not in old for e in new))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--"+key, required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--cross", action="store_true")
    modes.add_argument("--near", action="store_true", help="Compare the six near-word clips by phase")
    modes.add_argument("--repeat-tail", action="store_true", help="Synthetic partial repetition stress")
    modes.add_argument("--splice", action="store_true", help="Synthetic near-word stress only")
    modes.add_argument("--trim", action="store_true", help="Shorten synthetic near-word joins")
    parser.add_argument("--dry-run", action="store_true")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--folded", action="store_true", help="Require the pinned varied package on both sides")
    models.add_argument("--to-folded", action="store_true", help="Original baseline vs pinned varied candidate")
    args = parser.parse_args()
    expected = (a.MODEL, a.MODEL)
    if args.folded or args.to_folded:
        if __package__:
            from .pcr02_r1_fold import FOLDED
        else:
            from pcr02_r1_fold import FOLDED
        expected = (FOLDED if args.folded else a.MODEL, FOLDED)
    paths = (args.baseline, args.candidate)
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    binaries = hashes()
    if binaries[0] == binaries[1]:
        parser.error("Use distinct binaries")
    synthetic = args.splice or args.trim
    if args.near:
        cases = [(v, i, w, p) for g, i, w, p, v in a.reviewed(args.root) if g == "near-words"]
        count = 6
    elif args.repeat_tail:
        cases, count = list(repeats(args.root)), 30
    elif synthetic:
        cases, count = list(splices(args.root, args.trim)), 20
    else:
        cases, count = list(clips(args.root, args.cross)), 25 if args.cross else 145
    if len(cases) != count:
        raise ValueError("Unexpected clip count")
    digest = sha256()
    for _, _, _, pcm in cases:
        digest.update(sha256(pcm).digest())
    totals, changed = defaultdict(Counter), defaultdict(Counter)
    def test(item):
        group, index, word, clip = item
        values = Counter()
        for ms in range(30):
            pcm = a.padded(clip, ms)
            traces = []
            for exe, model in zip(paths, expected):
                ids, proc = a.run(exe, pcm, expected_model=model)
                if b" pack=49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49 " not in proc.stderr:
                    raise ValueError("Unexpected pack")
                traces.append(bounds(proc, ids))
            values.update(measure(word, *traces))
            if args.near and traces[0] != traces[1]:
                values[f"changed_ms_{ms}"] += 1
        return group, index, word, values
    if not args.dry_run:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for group, index, word, values in pool.map(test, cases):
                totals[group.split("/")[0]+"/"+str(word)].update(values)
                if values["trace_changed"]:
                    changed[f"{group}/{index}"].update(values)
    if hashes() != binaries:
        raise ValueError("Changed binary")
    print(json.dumps(dict(binaries=binaries, clips=len(cases), pcm_set=digest.hexdigest(),
                          dry_run=args.dry_run, totals=totals, changed=changed), sort_keys=True))


if __name__ == "__main__":
    main()
