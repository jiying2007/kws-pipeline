"""Research-only paired PCM gain stress on HI-MIA-CW and development clips."""
import argparse
from array import array
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import wave

if __package__:
    from .pcr02_r1_recall import classify, groups, replay
    from .pcr02_r1_stress import verify
else:
    from pcr02_r1_recall import classify, groups, replay
    from pcr02_r1_stress import verify


def competitors(root):
    base = root / "himia-hardneg-20260928"
    archive = base / "source-bundles/himia-cw-data.tgz"
    split = base / "speaker-split.json"
    manifest = root / "software-closure-20260928/phoneme-competitors/candidates110.jsonl"
    verify(split, "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1")
    verify(manifest, "a76ebd67d74ea41887cef5ee2c40c1c2484b31c8fb6204432ad4fdf0e3416caf")
    verify(archive, "5de169ac1931a0eab46546c477965edad23069f0a2c0c4eb14e798814f83c91a")
    roles = json.loads(split.read_bytes())
    rows = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = "16k_wav_file/" + Path(row["audio_path"]).name
        if name in rows or row["keyword_id"] is not None:
            raise ValueError("Invalid negative manifest")
        rows[name] = row
    speakers = {row["speaker_id"] for row in rows.values()}
    if (len(rows) != 110 or speakers != set(roles["train_speakers"])
            or speakers.intersection(roles["holdout_speakers"])):
        raise ValueError("Unexpected development split")
    clips = {}
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            if item.name not in rows:
                continue
            if not item.isfile() or item.name in clips:
                raise ValueError("Invalid archive member")
            raw = source.extractfile(item).read()
            if hashlib.sha256(raw).hexdigest() != rows[item.name]["file_sha256"]:
                raise ValueError("Audio checksum mismatch")
            with wave.open(io.BytesIO(raw), "rb") as wav:
                pcm = wav.readframes(wav.getnframes())
                if (wav.getparams()[:3] != (1, 2, 16000) or not pcm
                        or len(pcm) != wav.getnframes() * 2):
                    raise ValueError("Invalid audio")
                clips[item.name] = pcm
    if clips.keys() != rows.keys():
        raise ValueError("Missing audio")
    return [(0, clips[name]) for name in rows]


def scale(pcm, shift):
    values = array("h", pcm)
    if sys.byteorder == "big":
        values.byteswap()
    clipped = 0
    for i, value in enumerate(values):
        if shift < 0:
            scaled = (abs(value) >> -shift) * (-1 if value < 0 else 1)
        else:
            scaled = value << shift
        if not -32768 <= scaled <= 32767:
            clipped += 1
            scaled = min(32767, max(-32768, scaled))
        values[i] = scaled
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes(), clipped


def measure(case, program):
    group, index, label, pcm = case
    results = []
    for shift in (0, -1, -2, 1):
        audio, clipped = scale(pcm, shift)
        for offset in (0, 10, 14):
            data = bytes(32 * (600 + offset)) + audio + bytes(8000)
            outcome = classify(label, replay(program, data))
            results.append((group, index, label, shift, offset, clipped, outcome))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    sets = list(groups(args.root)) + [("hi-mia-cw-train", competitors(args.root))]
    cases = [(name, i, label, pcm) for name, rows in sets for i, (label, pcm) in enumerate(rows)]
    if len({pcm for _, _, _, pcm in cases}) != 240 or len(cases) != 240:
        raise ValueError("Invalid or duplicated inputs")
    print(json.dumps(dict(clips=len(cases), shifts=[0, -1, -2, 1], offsets_ms=[0, 10, 14],
                          replay_sha256=hashlib.sha256(args.replay.read_bytes()).hexdigest())), flush=True)
    if args.dry_run:
        return
    totals = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for results in pool.map(lambda case: measure(case, args.replay), cases):
            base = {}
            for group, index, label, shift, offset, clipped, outcome in results:
                if shift == 0:
                    base[offset] = outcome
                bucket = group if group in ("near-words", "hi-mia-cw-train") else "other"
                counts = totals[bucket, label, shift]
                counts[outcome] += 1
                counts["clipped_clips"] += int(offset == 0 and clipped > 0)
                correct = "hit" if label else "negative_clear"
                counts["lost"] += int(base[offset] == correct and outcome != correct)
                counts["gained"] += int(base[offset] != correct and outcome == correct)
                if args.details:
                    print(json.dumps(dict(group=group, index=index, label=label, shift=shift,
                                          offset=offset, clipped=clipped, outcome=outcome)))
    for (group, label, shift), counts in sorted(totals.items()):
        print(json.dumps(dict(group=group, label=label, shift=shift, counts=counts)))


if __name__ == "__main__":
    main()
