"""Development-only comparison of complete streams, with no reset at joins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import wave


def read_clip(directory, filename, row):
    if Path(filename).name != filename:
        raise ValueError("Invalid basename")
    path = directory / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
        raise ValueError("Unexpected clip hash")
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected mono 16k PCM16")
        return f.readframes(f.getnframes())


def datasets(root, reader=read_clip):
    refs = root / "qwen-tts-20260928/reviewed-split/mix-qwen-provenance.json"
    audio = root / "dataset-archive-candidates/qwen3-reviewed-v1/audio"
    clips = []
    for row in json.loads(refs.read_text(encoding="utf-8"))["audio_files"]:
        name = row["recording"]
        label = {"kw1": 1, "kw2": 2, "suffix": 0, "repeat": 0}[name.split("-")[1]]
        clips.append((label, reader(audio, name + ".wav", row)))
    if len(clips) != 20 or sum(bool(x) for x, _ in clips) != 10:
        raise ValueError("Expected Qwen20")
    yield "qwen20-repeat3", clips * 3
    for dataset, size in (("qwen3-holdout", 8), ("spark-holdout", 18)):
        directory = root / "software-closure-20260928" / dataset
        clips = []
        for line in (directory / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            label = {"你好小窝": 1, "小窝小窝": 2, "你好你好": None, "窝小窝": None}[row["text"]]
            if row["keyword_id"] != label:
                raise ValueError("Label mismatch")
            clips.append((label, reader(directory, Path(row["audio_path"]).name, row)))
        if len(clips) != size:
            raise ValueError("Unexpected development split")
        yield dataset, clips
        yield dataset + "-reverse", clips[::-1]


def development_clips(root):
    if __package__:
        from .pcr02_r1_recall import groups
    else:
        from pcr02_r1_recall import groups
    clips = [(label, pcm) for _, cases in groups(root) for label, pcm in cases]
    if len(clips) != 130 or sum(bool(label) for label, _ in clips) != 70:
        raise ValueError("Incomplete development inputs")
    return clips


def shuffled_datasets(root, count):
    # Digest order is independent of filesystem traversal and Python version.
    clips = development_clips(root)
    for trial in range(count):
        seed = trial.to_bytes(4, "big")
        ordered = sorted(clips, key=lambda item: hashlib.sha256(seed + item[1]).digest())
        yield f"development130-order{trial}", ordered


def level_datasets(root):
    if __package__:
        from .pcr02_r1_gain import scale
    else:
        from pcr02_r1_gain import scale
    for name, clips in shuffled_datasets(root, 4):
        for mode, shifts in (("unity", (0,)), ("half", (-1,)), ("quarter", (-2,)),
                             ("changing", (0, -2, -1))):
            yield name + "-" + mode, [
                (label, scale(pcm, shifts[i % len(shifts)])[0])
                for i, (label, pcm) in enumerate(clips)]


def repeated_datasets(root):
    # Separate silence segments keep the scoring windows on the original PCM.
    clips = development_clips(root)
    for gap in (0, 250, 500):
        stream = []
        for clip in clips:
            stream.extend((clip, (0, bytes(gap * 32)), clip, (0, bytes(1800 * 32))))
        yield f"development130-repeat-gap{gap}", stream


def negative_order(size, seed=None):
    """Euler circuit over ordered pairs, including each clip joined to itself."""
    if not 1 <= size <= 60:
        raise ValueError("Unexpected negative subset size")
    counts = [0] * size
    edges = [list(range(size)) for _ in range(size)]
    if seed is not None:
        if not 0 <= seed < 2**32:
            raise ValueError("Expected an unsigned 32-bit seed")
        for src, row in enumerate(edges):
            prefix = seed.to_bytes(4, "big") + bytes([src])
            row.sort(key=lambda dst: hashlib.sha256(prefix + bytes([dst])).digest())
    stack, reverse = [0], []
    while stack:
        src = stack[-1]
        if counts[src] == size:
            reverse.append(stack.pop())
        else:
            stack.append(edges[src][counts[src]])
            counts[src] += 1
    return reverse[::-1]


def negative_pairs(root, seed=None):
    clips = development_clips(root)
    negatives = [audio for label, audio in clips if not label]
    if len(negatives) != 60 or len(set(negatives)) != 60 or [k for k, _ in clips[:2]] != [2, 1]:
        raise ValueError("Expected two positive controls and 60 unique negatives")
    controls = [(label, audio + bytes(32000)) for label, audio in clips[:2]]
    name = "negative-ordered-pairs" + ("" if seed is None else f"-seed{seed}")
    yield name, controls + [(0, negatives[i]) for i in negative_order(60, seed)]


def evaluate(exe, clips, negative_probe=False):
    pcm = bytearray()
    targets = []
    for index, (label, audio) in enumerate(clips):
        start = len(pcm) // 2
        pcm.extend(audio)
        if label:
            targets.append((index, label, start, len(pcm) // 2))
    run = subprocess.run([exe.resolve()], input=pcm, capture_output=True, check=True,
                         timeout=900 if negative_probe else 90)
    remaining = targets.copy()
    extra, joins = [], []
    bounds = [list(map(int, line.split()[1:])) for line in run.stderr.splitlines()
              if line.startswith(b"R1_BOUNDS ")]
    lines = run.stdout.splitlines()
    if len(bounds) != len(lines) or not lines:
        raise ValueError("Expected a trace-enabled positive control and matching frame bounds")
    for line, (word, first_frame, last_frame) in zip(lines, bounds):
        event = json.loads(line)
        end = event["end_sample"]
        first = 720 + first_frame * 480
        if (not 0 < first <= end <= len(pcm) // 2 or word not in (1, 2)
                or word != event["keyword_id"] or end != 720 + last_frame * 480):
            raise ValueError("Invalid event")
        # Input dependency only. This is not a word-end annotation.
        for item in remaining:
            _, label, start, stop = item
            if label == word and start < first <= stop and end <= stop + 4800:
                remaining.remove(item)
                break
        else:
            extra.append([word, end])
            if any(label == word and first <= start < end <= stop + 4800
                   for _, label, start, stop in targets):
                joins.append(end)
    if negative_probe:
        stats = [line for line in run.stderr.splitlines() if line.startswith(b"bytes=")]
        if (remaining or len(stats) != 1 or
                not stats[0].startswith(f"bytes={len(pcm)} events={len(lines)} ".encode())):
            raise ValueError("Missing negative-stream controls or incomplete replay")
    return dict(targets=len(targets), matched=len(targets) - len(remaining),
                missed_indices=[item[0] for item in remaining], extra=extra, early_prefix=joins,
                sha256=hashlib.sha256(run.stdout).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, action="append", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pair-seed", type=int,
                        help="Change the Euler traversal of --negative-pairs without changing coverage")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--negative-pairs", action="store_true",
                       help="Two positive controls then all 3600 ordered negative joins")
    modes.add_argument("--levels", action="store_true",
                       help="Replay four fixed orders with constant and changing gain")
    modes.add_argument("--repeat-pairs", action="store_true",
                       help="Play each clip twice with three different pauses between repetitions")
    modes.add_argument("--shuffle", type=int, default=0,
                        help="Instead of standard streams, run N deterministic orders of 130 clips")
    args = parser.parse_args()
    if args.pair_seed is not None and (not args.negative_pairs or not 0 <= args.pair_seed < 2**32):
        parser.error("--pair-seed requires --negative-pairs and an unsigned 32-bit seed")
    if not 0 <= args.shuffle <= 1000:
        parser.error("Expected shuffle count between 0 and 1000")
    if args.negative_pairs:
        streams = negative_pairs(args.root, args.pair_seed)
    elif args.levels:
        streams = level_datasets(args.root)
    elif args.repeat_pairs:
        streams = repeated_datasets(args.root)
    elif args.shuffle:
        streams = shuffled_datasets(args.root, args.shuffle)
    else:
        streams = datasets(args.root)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, clips in streams:
            if args.dry_run:
                print(name, len(clips))
                continue
            jobs = [pool.submit(evaluate, exe, clips, args.negative_pairs) for exe in args.replay]
            for exe, job in zip(args.replay, jobs):
                print(json.dumps(dict(stream=name, variant=exe.parent.name, **job.result())))


if __name__ == "__main__":
    main()
