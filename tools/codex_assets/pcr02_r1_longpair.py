"""Matched clean/far probes inside long, uninterrupted HI-MIA-CW development streams."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tarfile
import wave

if __package__:
    from .pcr02_qivw_pair import parse_samples
    from .pcr02_r1_soak import assemble, run, windows
    from .pcr02_r1_stress import verify
    from .pcr02_r1_scenes import load
else:
    from pcr02_qivw_pair import parse_samples
    from pcr02_r1_soak import assemble, run, windows
    from pcr02_r1_stress import verify
    from pcr02_r1_scenes import load

TERMS = frozenset("你好米 你好你好 好咪好咪 米亚米亚 咪亚咪亚 你好 好米好米 好咪亚 你好咪 你好亚 好米亚 你米亚".split())


def names(lines, train, holdout):
    if train & holdout:
        raise ValueError("Overlapping speaker roles")
    selected, seen = [], set()
    for line in lines:
        name, text = line.split("\t")
        speaker = name.split("_")[0]
        if (name in seen or Path(name).name != name or not name.endswith(".wav")
                or text not in TERMS or speaker not in train | holdout):
            raise ValueError("Invalid negative entry")
        seen.add(name)
        if speaker in train:
            selected.append("16k_wav_file/" + name)
    return selected, len(seen)


def greetings(order, lines):
    transcripts = dict(line.split("\t") for line in lines)
    selected = {}
    for i, path in enumerate(order):
        name = Path(path).name
        if transcripts[name] == "你好":
            speaker = name.split("_")[0]
            selected.setdefault(speaker, path)
            if i == 1235:  # Include the prior long-stream counterexample.
                selected[speaker] = path
    if len(selected) != 20 or order[1235] not in selected.values():
        raise ValueError("Incomplete greeting coverage")
    return list(selected.values())


def negatives(root, *, greetings_only=False, prior_only=False):
    base = root / "himia-hardneg-20260928"
    split = base / "speaker-split.json"
    resource = base / "source-bundles/himia-cw-resource.tgz"
    data = resource.with_name("himia-cw-data.tgz")
    verify(split, "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1")
    verify(resource, "8628c75e6ec534a9458229d5ac5267e696b953b5f905c26f889187f6de1ee4e4")
    verify(data, "5de169ac1931a0eab46546c477965edad23069f0a2c0c4eb14e798814f83c91a")
    roles = json.loads(split.read_bytes())
    train, holdout = set(roles["train_speakers"]), set(roles["holdout_speakers"])
    with tarfile.open(resource) as tar:
        lines = tar.extractfile("transcription.txt").read().decode().splitlines()
    order, total = names(lines, train, holdout)
    if (len(train), len(holdout), len(order), total) != (20, 15, 9337, 16343):
        raise ValueError("Changed split")
    if greetings_only or prior_only:
        chosen = greetings(order, lines)
        order = [order[1235]] if prior_only else chosen
    selected, clips = set(order), {}
    with tarfile.open(data, "r|gz") as tar:
        for item in tar:
            if item.name not in selected:
                continue
            if not item.isfile() or item.name in clips:
                raise ValueError("Invalid WAV member")
            with wave.open(io.BytesIO(tar.extractfile(item).read()), "rb") as wav:
                pcm = wav.readframes(wav.getnframes())
                if (wav.getparams()[:3] != (1, 2, 16000) or not pcm
                        or len(pcm) != 2 * wav.getnframes()):
                    raise ValueError("Invalid WAV")
                clips[item.name] = pcm
    if clips.keys() != selected:
        raise ValueError("Missing recording")
    return [clips[n] for n in order]


def plans(clean, far, repeats=15):
    probes, meta = {"clean": [], "far": []}, []
    for _ in range(repeats):
        for i, (key, (word, original)) in enumerate(clean.items()):
            if not word:
                continue
            transformed = far[key]
            if len(transformed) < len(original):
                raise ValueError("Shortened scene")
            probes["clean"].append((word, original.ljust(len(transformed), b"\0")))
            probes["far"].append((word, transformed))
            meta.append((word, i))
    return probes, meta


def compare(meta, clean, far):
    missed = [set(x["missed"]) for x in (clean, far)]
    if any(not s <= set(range(len(meta))) for s in missed):
        raise ValueError("Invalid miss index")
    rows = {}
    for i, (word, source) in enumerate(meta):
        row = rows.setdefault(source, Counter())
        a, b = (i not in s for s in missed)
        row.update(total=1, clean=int(a), far=int(b), lost=int(a and not b),
                   gained=int(b and not a))
        row["word"] = word
    for name, report in (("clean", clean), ("far", far)):
        if [sum(r[name] for r in rows.values() if r["word"] == w)
                for w in (1, 2)] != report["matched"]:
            raise ValueError("Mismatched hit counts")
    return rows


def original_ends(targets, meta, clean):
    sources = list(clean.values())
    result = []
    if len(targets) != len(meta):
        raise ValueError("Incomplete probe plan")
    for (word, start, stop), (label, index) in zip(targets, meta):
        expected, pcm = sources[index]
        end = start + len(pcm)//2
        if word != label or label != expected or not start < end <= stop:
            raise ValueError("Inconsistent clean boundary")
        result.append((word, start, end))
    return result


def junction(exe, data, target, size):
    _, start, stop = target
    left = start // 1920 * 1920 - 96000
    if left < 0 or not 0 < size <= 2*(start-left) or size % 2:
        raise ValueError("Previous clip outside context")
    p = bytes(data[2*left:2*start])
    q = bytes(data[2*start:2*stop])
    r = bytes(data[2*stop:2*stop+32000])
    prior = bytes(len(p)-size) + p[-size:]
    views = {"local": p+q+r, "no_prior": p[:-size]+bytes(size)+q+r,
             "no_target": p+bytes(len(q))+r, "pair": prior+q+bytes(len(r)),
             "target": bytes(len(p))+q+bytes(len(r)), "prior": prior+bytes(len(q)+len(r))}

    def probe(job):
        key, ms = job
        pcm = bytes(32*ms) + views[key]
        result = subprocess.run([exe], input=pcm, capture_output=True, check=True, timeout=30)
        join = start - left + 16*ms
        trace = [(w, 720 + 480*a - join, 720 + 480*b - join)
                 for w, a, b in (map(int, line.split()[1:]) for line in result.stderr.splitlines()
                                 if line.startswith(b"R1_BOUNDS "))]
        if [e[0] for e in trace] != parse_samples(result, len(pcm)//2):
            raise ValueError("Callback trace mismatch")
        return key, ms, trace
    reports = {k: Counter() for k in views}
    initial = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for key, ms, trace in pool.map(probe, [(k, m) for k in views for m in range(30)]):
            if ms == 0:
                initial[key] = trace
            reports[key][",".join(str(e[0]) for e in trace) or "none"] += 1
    return dict(initial=initial, phases=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--windows", action="store_true",
                        help="Only replay aligned local and silence controls, including strict clean end")
    parser.add_argument("--junction", type=int, help="Isolate preceding clip at a target index")
    args = parser.parse_args()
    binary = sha256(args.replay.read_bytes()).hexdigest()
    clean, scenes = load(args.root)
    probes, meta = plans(clean, scenes["far_motor"])
    if args.junction is not None and (args.windows or not 0 <= args.junction < len(meta)):
        parser.error("Choose one valid junction without --windows")
    clips = negatives(args.root)
    report = dict(binary=binary, negatives=len(clips), dry_run=args.dry_run, windows=args.windows)
    jobs, aligned = {}, None
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, group in {"negative": [], **probes}.items():
            data, targets = assemble(clips, group)
            if group:
                if aligned is not None and targets != aligned:
                    raise ValueError("Probe timing mismatch")
                aligned = targets
            report[name] = dict(samples=len(data)//2, sha256=sha256(data).hexdigest())
            if args.junction is not None:
                if group:
                    i = args.junction
                    prior = (i+1)*len(clips)//(len(targets)+1) - 1
                    report[name].update(index=i, prior=prior, target=targets[i])
                    if not args.dry_run:
                        report[name]["junction"] = junction(args.replay, data, targets[i], len(clips[prior]))
            elif args.windows and group and not args.dry_run:
                report[name]["controls"] = windows(args.replay, data, targets, details=True)
                if name == "clean":
                    strict = original_ends(targets, meta, clean)
                    report[name]["strict"] = windows(args.replay, data, strict, details=True)
            elif not args.windows and not args.dry_run:
                jobs[name] = pool.submit(run, args.replay, data, targets)
        for name, future in jobs.items():
            report[name].update(future.result())
    if jobs:
        if any(report[k]["identity"] != report["negative"]["identity"] for k in jobs):
            raise ValueError("Different model or pack")
        report["paired"] = compare(meta, report["clean"], report["far"])
    if binary != sha256(args.replay.read_bytes()).hexdigest():
        raise ValueError("Binary changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
