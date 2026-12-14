"""Replay the local HI-MIA-CW development subset. No natural FAR claims."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import wave

if __package__:
    from .pcr02_qivw_pair import parse_replay
else:
    from pcr02_qivw_pair import parse_replay


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected input digest for {path.name}")


def load(root):
    archive = root / "source-bundles/himia-cw-data.tgz"
    manifest = root / "holdout-references.jsonl"
    verify(manifest, "64b37be8be6cdd51fac4d53f997f1a6005a946b99fcf1b3aa918dcc2670780bd")
    verify(archive, "5de169ac1931a0eab46546c477965edad23069f0a2c0c4eb14e798814f83c91a")
    groups = defaultdict(list)
    durations = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = "16k_wav_file/" + Path(row["audio_path"]).name
        if name in durations or row["expected"]:
            raise ValueError("Unexpected duplicate or label")
        groups[row["speaker_id"]].append(name)
        durations[name] = round(row["duration_s"] * 16000)
    pcm = {}
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            if item.name not in durations:
                continue
            if item.name in pcm or not item.isfile():
                raise ValueError("Invalid member")
            with wave.open(io.BytesIO(source.extractfile(item).read()), "rb") as wav:
                data = wav.readframes(wav.getnframes())
                if wav.getparams()[:3] != (1, 2, 16000) or len(data) != 2 * durations[item.name]:
                    raise ValueError("Unexpected PCM format or duration")
                pcm[item.name] = data
    if pcm.keys() != durations.keys():
        raise ValueError("Incomplete archive")
    return groups, pcm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--details", action="store_true", help="Include zero-based group and clip offsets")
    args = parser.parse_args()
    groups, pcm = load(args.root)
    summary = dict(clips=len(pcm), speakers=len(groups),
                   seconds=sum(map(len, pcm.values())) / 32000)
    if args.dry_run:
        print(json.dumps(summary))
        return

    def replay(names):
        starts = []
        data = bytearray()
        for name in names:
            starts.append(len(data) // 2)
            data.extend(pcm[name])
        result = subprocess.run([args.replay.resolve()], input=data, capture_output=True,
                                check=True, timeout=300)
        parse_replay(result, data)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        offsets = []
        near = 0
        for event in events:
            end = event["end_sample"]
            if not 0 < end <= len(data) // 2:
                raise ValueError("Invalid event offset")
            i = bisect_right(starts, end - 1) - 1
            offsets.append(dict(clip=i, end_in_clip=end - starts[i], keyword=event["keyword_id"]))
            near += int(i > 0 and end - starts[i] <= 8000)
        return len(events), near, result.stdout, offsets

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(replay, groups.values()))
    digest = hashlib.sha256()
    for _, _, raw, _ in results:
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    summary.update(events=sum(r[0] for r in results),
                   within_500ms_after_join=sum(r[1] for r in results),
                   event_sha256=digest.hexdigest())
    if args.details:
        summary["locations"] = [dict(group=i, **item) for i, r in enumerate(results) for item in r[3]]
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
