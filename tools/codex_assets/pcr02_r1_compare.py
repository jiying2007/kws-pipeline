"""Compare R1 reference and PCR02 proposals on Qwen20 or Spark18 clips."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import wave


def events(command, pcm, clock):
    result = subprocess.run(command, input=pcm, capture_output=True, check=True, timeout=30)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if clock == "end_sample":
        for row in rows:
            if row["slot"] != 2 - row["keyword_id"] or row["confidence"] != -1:
                raise ValueError("Bad R1 proposal metadata")
    return [(row["keyword_id"], row[clock]) for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "replay", "model-dir", "manifest", "audio"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Verify dataset only")
    parser.add_argument("--spark", action="store_true", help="Use Spark18 JSONL and probe/speed-probe under --audio")
    parser.add_argument("--tail-ms", type=int, choices=(0, 1000), default=0,
                        help="Append diagnostic silence after each clip, never in live audio")
    args = parser.parse_args()
    labels = {f"qwen3-{kind}-{speaker}": label
              for kind, label in (("kw1", 1), ("kw2", 2), ("suffix-kw2", 0), ("repeat-nihao", 0))
              for speaker in ("vivian", "serena", "uncle_fu", "dylan", "eric")}
    source = args.manifest.read_text(encoding="utf-8")
    if args.spark:
        entries = [json.loads(line) for line in source.splitlines()]
        expected_counts = {("你好小窝", 1): 6, ("小窝小窝", 2): 6, ("窝小窝", None): 6}
        if Counter((r["text"], r["keyword_id"]) for r in entries) != expected_counts:
            raise ValueError("Unexpected Spark18 labels")
        labels = {r["recording"]: r["keyword_id"] or 0 for r in entries}
        if len(labels) != 18 or len({r["file_sha256"] for r in entries}) != 18:
            raise ValueError("Duplicate Spark18 input")
    else:
        entries = json.loads(source)["audio_files"]
        if sorted(row["recording"] for row in entries) != sorted(labels):
            raise ValueError("Expected the exact 20-clip reviewed split")
    reference = [args.reference.resolve(), "--research", args.model_dir / "model.f32le",
                 args.model_dir / "frontend.f32le", "-"]
    misses, unexpected, mismatch = [], [], []
    after_eof = []
    for row in entries:
        name = row["recording"]
        if args.spark:
            original = Path(row["audio_path"])
            if original.parent.name not in {"probe", "speed-probe"}:
                raise ValueError("Unknown Spark18 source directory")
            path = args.audio / original.parent.name / original.name
        else:
            path = args.audio / (name + ".wav")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
            raise ValueError(f"Changed audio for {name}")
        with wave.open(str(path), "rb") as wav:
            if wav.getparams()[:3] != (1, 2, 16000):
                raise ValueError(f"Invalid PCM for {name}")
            pcm = wav.readframes(wav.getnframes())
        if args.dry_run:
            continue
        original_samples = len(pcm) // 2
        pcm += bytes(32 * args.tail_ms)
        expected = events(reference, pcm, "required_end_sample")
        actual = events([args.replay.resolve()], pcm, "end_sample")
        after_eof.extend((end - original_samples) / 16 for _, end in actual if end > original_samples)
        if expected != actual:
            mismatch.append(name)
        ids = [word for word, _ in actual]
        if labels[name] and not ids:
            misses.append(name)
        elif ids != ([labels[name]] if labels[name] else []):
            unexpected.append(name)
    if args.dry_run:
        print(f"Verified {len(entries)} input files, no inference run")
        return 0
    print(json.dumps(dict(clips=len(entries), misses=misses, unexpected=unexpected,
                          reference_mismatch=mismatch, tail_ms=args.tail_ms,
                          post_eof_dependency_ms=after_eof)))
    return 2 if mismatch else int(bool(misses or unexpected))


if __name__ == "__main__":
    raise SystemExit(main())
