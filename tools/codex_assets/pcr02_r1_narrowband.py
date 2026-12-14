"""Offline research. Pair clean and 8 kHz A-law stress on the same two streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_r1_soak as soak
    from .pcr02_r1_paths import reviewed
else:
    import pcr02_r1_soak as soak
    from pcr02_r1_paths import reviewed


CLEAN = {"negative": "02bbc0d1fd70aaf52cb6752a866b97a329b684ee6ca2a0392711fd4414cf5717",
         "mixed": "177fac6bc26168010b77680bd7dcf5e021fffeba9599a9cbd43d4e20dd87279f"}


def convert(exe, data, source, target):
    def fmt(key):
        return ["-f", "alaw" if key == "alaw" else "s16le",
                "-ar", "16000" if key == "s16le" else "8000", "-ac", "1"]
    return subprocess.run([exe, "-nostdin", "-v", "error", *fmt(source), "-i", "pipe:0",
                           *fmt(target), "pipe:1"], input=data, capture_output=True,
                          check=True, timeout=180).stdout


def narrowband(exe, data, linear=False):
    if not data or len(data) % 2:
        raise ValueError("Expected PCM16")
    codec = "pcm8" if linear else "alaw"
    samples = (len(data)+3)//4
    coded = convert(exe, data, "s16le", codec)
    if len(coded) != samples*(2 if linear else 1):
        raise ValueError("Unexpected 8 kHz coverage")
    decoded = convert(exe, coded, codec, "s16le")
    if len(decoded) != samples*4:
        raise ValueError("Incomplete decoded stream")
    # Odd input sample counts round up at 8 kHz. Discard only that extra sample.
    return decoded[:len(data)]


def streams(root, ffmpeg, linear=False):
    groups, pcm = soak.load(root / "himia-hardneg-20260928")
    negatives = [pcm[n] for names in groups.values() for n in names]
    probes = [(k, data) for k, data in soak.development_clips(root) if k]
    result = {}
    for name, cases in (("negative", []), ("mixed", probes)):
        clean, targets = soak.assemble(negatives, cases)
        if sha256(clean).hexdigest() != CLEAN[name]:
            raise ValueError("Changed development input")
        result[name] = clean, targets
        result[name+("_linear" if linear else "_alaw")] = narrowband(ffmpeg, clean, linear), targets
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ffmpeg", type=Path, required=True)
    p.add_argument("--replay", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--reference", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--linear", action="store_true", help="Use 8 kHz linear PCM as a bandwidth control")
    p.add_argument("--reviews", action="store_true", help="Group by ASR verdict on unmodified source")
    args = p.parse_args()
    if not (args.plan or args.dry_run or args.replay):
        p.error("Supply --replay for inference")
    ff = args.ffmpeg.resolve(strict=True)
    replay = args.replay.resolve(strict=True) if args.replay else None

    def hashes():
        return {k: sha256(v.read_bytes()).hexdigest()
                for k, v in (("ffmpeg", ff), ("replay", replay)) if v}

    before = hashes()
    inputs = streams(args.root, ff, args.linear)
    keys = {k: sha256(data).hexdigest() for k, (data, _) in inputs.items()}
    lengths = {keys[k]: len(data)//2 for k, (data, _) in inputs.items()}
    if len(lengths) != 4 or before != hashes():
        raise ValueError("Repeated input or changed artifact")
    if args.plan:
        for key, samples in lengths.items():
            print(json.dumps(soak.field.delivery_identity(key, samples, True), sort_keys=True))
        return
    if args.reference:
        with args.reference.open(encoding="utf8") as lines:
            ids, ends = soak.field.delivery_reference(lines, lengths, True)
    report = dict(artifacts=before, pcm=keys, lengths=lengths, inference=not args.dry_run,
                  vendor_rows_checked=bool(args.reference))
    if not args.dry_run:
        labels = None
        if args.reviews:
            probes = [(k, data) for k, data in soak.development_clips(args.root) if k]
            labels = soak.probe_reviews(probes, reviewed(args.root))
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {k: pool.submit(soak.run, replay, data, targets, feed_only=True)
                    for k, (data, targets) in inputs.items()}
            rows = {k: job.result() for k, job in jobs.items()}
        if len({tuple(row["identity"]) for row in rows.values()}) != 1:
            raise ValueError("Different model or pack")
        for key, row in rows.items():
            targets, samples = inputs[key][1], lengths[keys[key]]
            verdicts = labels if targets else None
            row["delivery"] = soak.delivery_report(row["callbacks"], targets, samples, verdicts)
            if args.reference:
                vendor = list(zip(ids[keys[key]], ends[keys[key]]))
                row["vendor"] = soak.delivery_report(vendor, targets, samples, verdicts)
                row["paired"] = soak.paired_callbacks(row["callbacks"], vendor, targets, samples)
        report["changes"] = soak.callback_changes(rows["mixed"]["callbacks"],
            rows["mixed_linear" if args.linear else "mixed_alaw"]["callbacks"],
            inputs["mixed"][1], lengths[keys["mixed"]])
        report["runs"] = rows
    if before != hashes():
        raise ValueError("Changed runtime")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
