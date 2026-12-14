"""Offline prefix confirmation study. No events are emitted to a live session."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_tail_mask import parse, scores, tail
else:
    from pcr02_r1_tail_mask import parse, scores, tail


def anchor(rows):
    # Select the first folded XIAO WO XIAO without knowing a target boundary.
    peaks = []
    last = 0
    for i, (word, _, _) in enumerate(rows):
        if word and word != last:
            peaks.append(word)
            if peaks[-3:] == [3, 4, 3]:
                return 720 + i*480
        last = word
    return None


def truncated(data, point, delay=90):
    stop = point + 16*delay
    if stop*2 >= len(data):
        return None
    return data[:2*stop] + bytes(len(data)-2*stop)


def observe(retry, data):
    p = subprocess.run([retry, "--trace-wo"], input=data, capture_output=True,
                       timeout=30, check=True)
    samples = len(data)//2
    out = p.stdout.decode()
    hits = [tuple(map(int, line.split()[1:])) for line in out.splitlines() if line.startswith("HIT ")]
    parse(out, samples, hits)
    rows = scores(p.stderr.decode().splitlines(), (samples-720)//480+1)
    return hits, anchor(rows)


def inputs(clips, tails, anchors, challenge):
    for i, (word, audio) in enumerate(clips):
        if challenge:
            if i not in anchors:
                continue
            for delta in (-180, -120, -60, 0):
                stop = anchors[i]+16*delta
                if not 720 <= stop < len(audio)//2:
                    continue
                for s, suffix in enumerate(tails):
                    yield (str(delta), i, s), audio[:2*stop]+suffix
        else:
            for s, suffix in enumerate(tails):
                yield ("word%d" % word, i, s), audio+suffix


def study(binary, retry, clips, tails, challenge):
    anchors = {}
    if challenge:
        for i, (word, audio) in enumerate(clips):
            if word == 2:
                _, point = observe(retry, audio+bytes(480*32))
                if point is not None:
                    anchors[i] = point
        if not anchors:
            raise ValueError("Missing K2 controls")
    def probe(item):
        job, data = item
        primary, point = observe(retry, data)
        secondary = None
        current = None
        if point and not primary:
            cut = truncated(data, point)
            if cut is not None:
                secondary, check = observe(retry, cut)
                if check != point:
                    raise ValueError("Prefix changed")
                if secondary:
                    # Confirm each proposed change with the independent SDK executable.
                    for pcm, expected in ((data, primary), (cut, secondary)):
                        words, ends, _, model = tail.evaluate(binary, pcm, False)
                        current = tail.field.check_identity(model, current)
                        if list(zip(words, ends)) != expected:
                            raise ValueError("SDK disagrees")
        return job, primary, point, secondary, current

    groups, changes, trace, active = {}, [], [], None
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job, primary, point, secondary, current in pool.map(
                probe, inputs(clips, tails, anchors, challenge)):
            group, i, s = job
            row = groups.setdefault(group, Counter())
            row["cases"] += 1
            row["anchor"] += point is not None
            row["primary"] += bool(primary)
            row["attempt"] += secondary is not None
            row["primary_k2"] += [w for w, _ in primary] == [2]
            if not challenge and primary and [w for w, _ in primary] != [clips[i][0]]:
                row["wrong_or_extra"] += 1
            if secondary:
                active = tail.field.check_identity(current, active)
                if len(secondary) == 1 and secondary[0][0] == 2 and secondary[0][1] > point:
                    row["proposed"] += 1
                    changes.append([group, i, s, point, secondary[0][1]])
                else:
                    row["rejected"] += 1
            trace.append((job, primary, point, secondary))
    controls = []
    if challenge:
        for group, i, s, point, _ in changes:
            stop = anchors[i]+16*int(group)
            left, right = clips[i][1][:2*stop], tails[s]
            def control(pcm):
                words, _, _, current = tail.evaluate(binary, pcm, False)
                tail.field.check_identity(current, active)
                return words
            prefix_only = control(left+bytes(len(right)))
            suffix_only = control(truncated(bytes(len(left))+right, point))
            controls.append([i, s, group, stop, prefix_only, suffix_only])
    return dict(groups=groups, changes=changes, controls=controls, sdk_identity=active,
                event_sha256=tail.field.evidence_digest(trace), anchor_sources=len(anchors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "replay", "retry"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--challenge", action="store_true", help="Replace the end of K2 with active greetings")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    binaries = [p.resolve(strict=True) for p in (args.replay, args.retry)]
    clips, tails = tail.development_clips(args.root), tail.greetings(args.root)
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in binaries]
    report = dict(binaries=hashes(), inference=not args.dry_run, challenge=args.challenge,
                  input_sha256=tail.field.evidence_digest([(w, sha256(p).hexdigest()) for w, p in clips]),
                  suffix_sha256=sha256(b"".join(tails)).hexdigest())
    if not args.dry_run:
        report.update(study(*binaries, clips, tails, args.challenge))
        if hashes() != report["binaries"]:
            raise ValueError("Changed programs")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
