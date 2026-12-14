"""Same-voice K2 ending stress test. Scores never produce wake events."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_repeat_similarity import anchors, anchored_score
    from .pcr02_r1_stream import read_clip
    from .pcr02_field_pair import observed_delivery
else:
    from pcr02_r1_repeat_similarity import anchors, anchored_score
    from pcr02_r1_stream import read_clip
    from pcr02_field_pair import observed_delivery


# Original slow development clip, 30 padding phases. Not a deployment threshold.
DEVELOPMENT_MINIMA = (.9472323732976364, -5.958034354171769)


def inputs(root):
    def get(group, i, text):
        directory = root / "software-closure-20260928" / group
        item = json.loads((directory / "manifest.jsonl").read_text(encoding="utf8").splitlines()[i])
        if item["speaker_id"] != "Uncle_Fu" or item["text"] != text:
            raise ValueError("Unexpected speaker or prompt")
        return read_clip(directory, Path(item["audio_path"]).name, item)

    focus = get("qwen3-train", 9, "小窝小窝")
    wu = get("qwen-competitor-pilot", 3, "你好小吴")
    if len(focus) != 148480 or len(wu) < 68*960:
        raise ValueError("Unexpected input length")
    yield "original", focus + bytes(16000)
    for cut in (106, 110, 116):
        for label, tail in (("wo", focus[57*960:83*960]), ("xiao", focus[37*960:56*960]),
                            ("wu", wu[55*960:]), ("quiet", b"")):
            yield f"{cut}_{label}", focus[:cut*960] + tail + bytes(48000)


def human_tails(root, focus):
    if __package__:
        from .pcr02_r1_stress import load
        from .pcr02_r1_human_join import edges
    else:
        from pcr02_r1_stress import load
        from pcr02_r1_human_join import edges
    groups, clips = load(root / "himia-hardneg-20260928")
    if len(groups) != 15 or len(clips) != 7006:
        raise ValueError("Unexpected human corpus")
    for speaker, names in enumerate(groups.values()):
        if len(names) < 5:
            raise ValueError("Missing recordings")
        for i in range(5):
            audio = clips[names[(2*i+1)*len(names)//10]]
            start, end = edges(audio)
            for cut in (106, 110, 116):
                yield f"{cut}_{speaker}_{i}", focus[:cut*960] + audio[start:end] + bytes(48000)


def evidence(audio, rows):
    if not rows or any(len(row) != 6 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("Invalid path trace")
    peaks = anchors(rows)
    if peaks is None:
        return None
    return terminal(audio, rows, peaks)


def terminal(audio, rows, peaks):
    first, wo, second = peaks
    predicted = second + wo - first
    if predicted + 2 >= len(rows) or wo - first < 3:
        raise ValueError("Incomplete terminal context")
    similarity = anchored_score(audio, (wo - 6, predicted - 6))
    # Compare the same terminal frame to both blank and the strongest other phone.
    window = rows[predicted-2:predicted+3]
    margin = max(row[4] - max(*row[:4], row[5]) for row in window)
    return similarity, margin


def report(values, limits):
    valid = [v for v in values if v is not None]
    sim, margin = limits
    return dict(anchored=len(valid), trials=len(values),
                ranges=[[min(c), max(c)] for c in zip(*valid)],
                similarity=sum(s >= sim for s, _ in valid),
                joint=sum(s >= sim and m >= margin for s, m in valid))


def triples(rows):
    """All consecutive folded XIAO WO XIAO prefixes, without resetting at joins."""
    peaks = []
    last = 0
    for i, row in enumerate(rows):
        label = max(range(6), key=row.__getitem__)
        if label and label != last:
            peaks = (peaks + [(i, label)])[-3:]
            if [v for _, v in peaks] == [3, 4, 3]:
                yield tuple(n for n, _ in peaks)
        last = label


def continuous(exe, root, mixed, limits, dry):
    if __package__:
        from . import pcr02_r1_soak as soak
    else:
        import pcr02_r1_soak as soak
    groups, clips = soak.load(root / "himia-hardneg-20260928")
    targets = [(k, audio) for k, audio in soak.development_clips(root) if k] if mixed else []
    data, marks = soak.assemble([clips[n] for names in groups.values() for n in names], targets)
    samples = len(data)//2
    output = dict(samples=samples, pcm=sha256(data).hexdigest(), targets=len(marks))
    if dry:
        return output
    result = subprocess.run([exe, "--live-delivery"], input=data, capture_output=True,
                            timeout=1800, check=True)
    observed_delivery(result, samples, "block")
    actual = soak.score(result, samples, marks)
    rows = [tuple(map(float, line.split()[2:])) for line in result.stderr.splitlines()
            if line.startswith(b"R1_PATH ")]
    if len(rows) != (samples-720)//480+1 or any(
            len(row) != 6 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError("Incomplete continuous trace")
    prefixes, candidates = scan(data, rows, marks, limits)
    return dict(output, actual=actual, prefixes=prefixes, slow=candidates, frames=len(rows))


def scan(data, rows, marks, limits):
    candidates = []
    prefixes = 0
    for a, b, c in triples(rows):
        prefixes += 1
        if not (9 <= b-a <= 16 and 23 <= c-b <= 36):
            continue
        end = c+b-a+2
        similarity, margin = terminal(data, rows, (a, b, c))
        inside = [i for i, (k, s, e) in enumerate(marks)
                  if k == 2 and s < 720+480*a and 720+480*end <= e+4800]
        candidates.append(dict(frames=[a, b, c], similarity=similarity, margin=margin,
                               targets=inside, joint=similarity >= limits[0] and margin >= limits[1]))
    return prefixes, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stream", choices=("mixed", "negative"))
    mode.add_argument("--human-tails", action="store_true")
    args = parser.parse_args()
    exe = args.trace.resolve(strict=True)
    digest = sha256(exe.read_bytes()).hexdigest()
    clips = dict(inputs(args.root))
    if args.human_tails:
        clips = dict(human_tails(args.root, clips["original"]))
    pcm = sha256(b"".join(sha256(x).digest() for x in clips.values())).hexdigest()
    output = dict(trace=digest, pcm=pcm, clips=len(clips))
    if args.stream:
        output["stream"] = continuous(exe, args.root, args.stream == "mixed",
                                      DEVELOPMENT_MINIMA, args.dry_run)
        if sha256(exe.read_bytes()).hexdigest() != digest:
            raise ValueError("Trace program changed")
        print(json.dumps(output, sort_keys=True))
        return
    if args.dry_run:
        print(json.dumps(output))
        return

    def observe(audio):
        result = subprocess.run([exe, "--live-delivery"], input=audio, capture_output=True,
                                check=True, timeout=30)
        ids, _ = observed_delivery(result, len(audio)//2, "block")
        rows = [list(map(float, line.split()[2:])) for line in result.stderr.splitlines()
                if line.startswith(b"R1_PATH ")]
        if len(rows) != (len(audio)//2-720)//480+1:
            raise ValueError("Incomplete phase trace")
        return evidence(audio, rows), len(ids)

    if args.human_tails:
        groups = {key: [] for key in ("106", "110", "116")}
        with ThreadPoolExecutor(4) as pool:
            for name, outcome in zip(clips, pool.map(observe, clips.values())):
                groups[name.split("_")[0]].append(outcome)
        limits = DEVELOPMENT_MINIMA
    else:
        groups, limits = phases(observe, clips)
    output["development_minima"] = limits
    output["groups"] = {k: dict(report([v for v, _ in g], limits),
                                actual_events=sum(n for _, n in g)) for k, g in groups.items()}
    if sha256(exe.read_bytes()).hexdigest() != digest:
        raise ValueError("Trace program changed")
    print(json.dumps(output, sort_keys=True))


def phases(observe, clips):
    groups = {}
    with ThreadPoolExecutor(4) as pool:
        for key, clip in clips.items():
            groups[key] = list(pool.map(observe, (bytes(32*i) + clip for i in range(30))))
    original = [v for v, _ in groups["original"]]
    if any(v is None for v in original):
        raise ValueError("Missing original anchors")
    return groups, tuple(map(min, zip(*original)))


if __name__ == "__main__":
    main()
