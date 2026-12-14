"""Diagnose synthetic partial repetitions without writing audio or assigning human labels."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import wave

if __package__:
    from .pcr02_r1_inner import repeats, bounds, quiet_cut
    from .pcr02_r1_fold import a, FOLDED
else:
    from pcr02_r1_inner import repeats, bounds, quiet_cut
    from pcr02_r1_fold import a, FOLDED


def split(clip, width, gap):
    n = width * 32
    start = len(clip) - n
    end = start - gap * 32
    if (len(clip) % 2 or width <= 0 or gap < 0 or end < n or any(clip[end:start])
            or clip[end-n:end] != clip[start:]):
        raise ValueError("Invalid repeated suffix")
    return clip[:end], start, clip[start:]


def cases(root):
    clean, _ = a.load(root)
    controls = {}
    for i, (label, p) in enumerate(clean.values()):
        if label == 2:
            controls[f"clean/{i}"] = p
            controls[f"first/{i}"] = p[:quiet_cut(p)]
    trials = {}
    for name, index, _, pcm in repeats(root):
        i, gap = map(int, index.split("-"))
        ms = int(name[6:])
        first, start, tail = split(pcm, ms, gap)
        if first != controls[f"first/{i}"]:
            raise ValueError("First half mismatch")
        controls[f"tail/{i}/{ms}"] = tail
        trials[f"{i}/{ms}/{gap}"] = (pcm, start, tail)
    if len(controls) != 25 or len(trials) != 30:
        raise ValueError("Incomplete controls")
    return controls, trials


def attenuate(buf, divisor):
    samples = struct.unpack(f"<{len(buf)//2}h", buf)
    return struct.pack(f"<{len(samples)}h", *(round(x/divisor) for x in samples))


def windows(pcm, start, tail, ms):
    prefix = pcm[:start]
    if pcm[start:] != tail:
        raise ValueError("Bad join")
    return {key: a.padded(p, ms) for key, p in (
        ("original", pcm), ("prefix", prefix + bytes(len(tail))),
        ("tail", bytes(start) + tail), ("half", prefix + attenuate(tail, 2)),
        ("quarter", prefix + attenuate(tail, 4)))}


def replay(exe, job):
    key, (pcm, start, tail), ms = job
    join = (600 + ms)*16 + start//2
    result = Counter(cases=1)
    for kind, data in windows(pcm, start, tail, ms).items():
        ids, proc = a.run(exe, data, expected_model=FOLDED)
        events = bounds(proc, ids)
        if ids and ids != [2]:
            raise ValueError(f"Unexpected events {ids} at {key}, {ms}")
        if events:
            result[kind] += 1
            if kind == "original":
                _, first, last = events[0]
                result["before" if last <= join else "across" if first <= join else "after"] += 1
    return key, result


def offsets(root, exe, trials):
    pcm, start, tail = trials["0/240/90"]
    def scan(samples):
        clip = pcm[:start] + bytes(samples*2) + tail
        return replay(exe, (str(samples), (clip, start+2*samples, tail), 0))

    clean, _ = a.load(root)
    follow = {}
    for i, (label, speech) in enumerate(clean.values()):
        if label == 2:
            data = a.padded(pcm + speech)
            ids, proc = a.run(exe, data, expected_model=FOLDED)
            follow[i] = bounds(proc, ids)
    with ThreadPoolExecutor(4) as pool:
        return dict(sub_ms=dict(pool.map(scan, range(16))), follow=follow)


def noisy_tail(tail, db):
    """Use the same noise realization at each requested nominal SNR."""
    samples = struct.unpack(f"<{len(tail)//2}h", tail)
    rms = math.sqrt(sum(s*s for s in samples)/len(samples))
    sigma = rms * 10**(-db/20)
    rng = random.Random(851)
    out = (max(-32768, min(32767, s+round(rng.gauss(0, sigma)))) for s in samples)
    return struct.pack(f"<{len(samples)}h", *out)


def noise_trials(exe, trials):
    pcm, start, tail = trials["0/240/90"]
    jobs = [(db, a.padded(pcm[:start]+noisy_tail(tail, db), ms))
            for db in (35, 25, 15, 5) for ms in range(30)]
    def probe(job):
        db, data = job
        ids, _ = a.run(exe, data, expected_model=FOLDED)
        if ids and ids != [2]:
            raise ValueError("Unexpected noisy event")
        return db, len(ids)
    totals = Counter()
    with ThreadPoolExecutor(4) as pool:
        for db, count in pool.map(probe, jobs):
            totals[db] += count
    return totals


def recognizer(root):
    directory = root / "asr-standard-20260928"
    tools = directory / "sherpa-onnx-v1.13.8-linux-x64-shared"
    model = directory / "sherpa-onnx-zipformer-ctc-zh-int8-2025-07-03"
    exe, network, tokens = tools/"bin/sherpa-onnx-offline", model/"model.int8.onnx", model/"tokens.txt"
    for path, digest in (
        (exe, "3cca8d3f4a7edc19717fe49aecceab632727ed6a11f230fb64037cdb284c184a"),
        (network, "e291b9c468b651e2697caa09bc684326c3addc6a019e78eb537cfd1a8248ca07"),
        (tokens, "6fed8c6c248516f38e7faa19404b57413e8ce259f1cbc1fa4aebc86eac32fdfd"),
        (tools/"lib/libonnxruntime.so", "4b3607aebd1784b26b6f9b20e4bd974c7ab8287043e4d095cb7d2cb40b5e566e")):
        a.verified(path, digest)
    return [exe, f"--zipformer-ctc-model={network}", f"--tokens={tokens}", "--num-threads=1"]


def recognize(cmd, pcm):
    # The pinned ONNX export has fixed batch size one.
    with os.fdopen(os.memfd_create("partial"), "w+b") as audio:
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            wav.writeframes(pcm)
        audio.seek(0)
        fd = audio.fileno()
        result = subprocess.run([*cmd, f"/proc/self/fd/{fd}"], pass_fds=(fd,),
                                check=True, capture_output=True, timeout=120)
    text = json.loads(result.stdout)["text"]
    if not isinstance(text, str):
        raise ValueError("Invalid ASR result")
    return text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    studies = parser.add_mutually_exclusive_group()
    studies.add_argument("--offsets", action="store_true", help="Probe sub-ms delays and immediate K2 controls")
    studies.add_argument("--noise", action="store_true", help="Perturb only the copied samples")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--asr", action="store_true")
    modes.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.asr and (args.offsets or args.noise):
        parser.error("--offsets and --noise require replay")
    controls, trials = cases(args.root)
    clips = {**controls, **{k: p for k, (p, _, _) in trials.items()}}
    report = dict(clips=len(clips), dry_run=args.dry_run,
                  digest=sha256(b"".join(sha256(p).digest() for p in clips.values())).hexdigest())
    if args.asr:
        cmd = recognizer(args.root)
        if not args.dry_run:
            with ThreadPoolExecutor(3) as pool:
                report["transcripts"] = dict(zip(clips, pool.map(lambda p: recognize(cmd, p), clips.values())))
    else:
        report["binary"] = sha256(args.replay.read_bytes()).hexdigest()
        if args.noise and not args.dry_run:
            report["hits_per_30"] = noise_trials(args.replay, trials)
        elif args.offsets and not args.dry_run:
            report.update(offsets(args.root, args.replay, trials))
        elif not args.dry_run:
            rows = {k: Counter() for k in trials}
            jobs = ((k, case, ms) for k, case in trials.items() for ms in range(30))
            with ThreadPoolExecutor(4) as pool:
                for key, counts in pool.map(lambda job: replay(args.replay, job), jobs):
                    rows[key].update(counts)
            report.update(rows=rows, totals=sum(rows.values(), Counter()))
        if report["binary"] != sha256(args.replay.read_bytes()).hexdigest():
            raise ValueError("Replay changed")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
