"""Offline upper bound for separating repeated K2 halves from cross-recording joins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_slow import human, joins, sources, transform
else:
    from pcr02_r1_slow import human, joins, sources, transform

CONTROLS = [(69, j, 300) for j in (0, 11, 31, 41)] + [
    (31, 41, 600), (39, 31, 600), (39, 41, 600)]


def signature(pcm):
    """32 equally spaced time points, 32 log-energy bands, per-frame centering."""
    import numpy as np

    start, end = human.edges(pcm)
    audio = np.frombuffer(pcm[start:end], dtype="<i2")
    if len(audio) < 400:
        raise ValueError("Need a full 25 ms frame")
    offsets = np.linspace(0, len(audio) - 400, 32).round().astype(int)
    frames = audio[offsets[:, None] + np.arange(400)] * np.hanning(400)
    power = np.abs(np.fft.rfft(frames, n=512)[:, 1:]) ** 2
    bands = power.reshape(32, 32, 8).sum(axis=2)
    log = np.log1p(bands)
    centered = log - log.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered)
    if not norm:
        raise ValueError("No spectral contrast")
    return centered / norm


def summarize(scores):
    """A score at or above the weakest same-recording pair keeps all controls."""
    if not scores or any(i != j and (i, i) not in scores for i, j in scores):
        raise ValueError("Missing diagonal")
    ids = {i for i, _ in scores}
    if len(ids) < 2 or set(scores) != {(i, j) for i in ids for j in ids}:
        raise ValueError("Expected complete pair grid")
    same = [value for (i, j), value in scores.items() if i == j]
    other = {key: value for key, value in scores.items() if key[0] != key[1]}
    return dict(same=len(same), cross=len(other), weakest=min(same),
                strongest_cross=max(other.values()),
                cross_kept=sum(v >= min(same) for v in other.values()),
                same_above_cross=sum(v > max(other.values()) for v in same))


def compare(subset, rate, ffmpeg):
    halves = {}
    digest = sha256()
    for i, raw, verdict in subset:
        if verdict != "accepted":
            continue
        pcm = transform(raw, rate, ffmpeg)
        digest.update(sha256(pcm).digest())
        start, end = human.edges(pcm)
        cut = start + human.quiet_cut(pcm[start:end])
        halves[i] = signature(pcm[:cut]), signature(pcm[cut:])
    scores = {(i, j): float((left * right).sum())
              for i, (left, _) in halves.items() for j, (_, right) in halves.items()}
    report = summarize(scores)
    focus = scores[43, 43]
    report.update(pcm=digest.hexdigest(), focus=focus,
                  cross_at_focus=sum(i != j and v >= focus for (i, j), v in scores.items()))
    if rate == 80:
        report["slow_controls"] = [[i, j, scores[i, j]] for i, j, _ in CONTROLS]
    return report


def anchors(rows):
    peaks = []
    last = 0
    for index, row in enumerate(rows):
        if len(row) != 6:
            raise ValueError("Bad path row")
        label = max(range(6), key=row.__getitem__)
        if label and last != label:
            peaks.append((index, label))
        last = label
        if len(peaks) == 3:
            if [k for _, k in peaks] == [3, 4, 3]:
                return tuple(i for i, _ in peaks)
            return None
    return None


def anchored_score(pcm, pair):
    windows = []
    for frame in pair:
        stop = 720 + 480 * (frame + 8)
        start = stop - 9600
        if start < 0 or 2 * stop > len(pcm):
            raise ValueError("Incomplete anchored window")
        windows.append(signature(pcm[2*start:2*stop]))
    return float((windows[0] * windows[1]).sum())


def sweep(exe, subset, ffmpeg):
    def probe(audio):
        result = subprocess.run([exe, "--live-delivery"], input=audio, check=True,
                                capture_output=True, timeout=30)
        rows = [list(map(float, line.split()[2:])) for line in result.stderr.splitlines()
                if line.startswith(b"R1_PATH ")]
        if not rows:
            raise ValueError("Need PEAK_TRACE")
        peaks = anchors(rows)
        if peaks is None:
            return None
        first, wo, second = peaks
        pair = (first, second)
        shift = wo - first - 6
        return anchored_score(audio, pair), anchored_score(audio, [i + shift for i in pair])

    inputs = {"focus": next(p for i, p, _ in subset if i == 43) + bytes(16000)}
    inputs.update({str(key): pcm for key, pcm in joins(subset, ffmpeg) if key in CONTROLS})
    if len(inputs) != 1 + len(CONTROLS):
        raise ValueError("Missing slow controls")
    for cut in (106, 110, 112, 116):
        inputs[f"cut_{cut}"] = inputs["focus"][:960*cut] + bytes(48000)
    report = {}
    with ThreadPoolExecutor(4) as pool:
        for name, audio in inputs.items():
            values = [v for v in pool.map(probe, (bytes(32*n) + audio for n in range(30)))
                      if v is not None]
            report[name] = dict(count=len(values), ranges=[
                [min(column), max(column)] for column in zip(*values)])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Also evaluate windows anchored to XIAO peaks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    subset = sources(args.root)
    exe = args.ffmpeg.resolve(strict=True)
    digest = sha256(exe.read_bytes()).hexdigest()
    trials = {} if args.dry_run else {
        name: compare(subset, rate, exe)
        for name, rate in (("raw", None), ("unity", 100), ("slow", 80))}
    if args.trace:
        trace = args.trace.resolve(strict=True)
        identity = sha256(trace.read_bytes()).hexdigest()
        if not args.dry_run:
            trials["anchors"] = sweep(trace, subset, exe)
            if sha256(trace.read_bytes()).hexdigest() != identity:
                raise ValueError("Replay changed")
        trials["trace_sha256"] = identity
    if sha256(exe.read_bytes()).hexdigest() != digest:
        raise ValueError("Filter changed")
    print(json.dumps(dict(ffmpeg=digest, trials=trials), sort_keys=True))


if __name__ == "__main__":
    main()
