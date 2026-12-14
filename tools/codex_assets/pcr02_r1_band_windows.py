"""Research-only paired narrowband clip/context swaps and causal spectral folding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_r1_narrowband as nb
    from .pcr02_arm_replay import identity
else:
    import pcr02_r1_narrowband as nb
    from pcr02_arm_replay import identity

soak = nb.soak
DIVISORS = (8, 32, 128, 512)
EXPECTED = {
    "linear": "47ba9eca6da6dd54d3946548e59d10b5bb45fde9edcba7f0b0f0c5dd3c87237d",
    "alaw": "3679f50efd19372b80c5d815337c305d7e8844a6bdb84e063aae4162b26d1049",
}
NEGATIVE = {
    "linear": "cb4e5a98d75cfd3dfba89bb0c362000d85a3c28f7cf2e4f5abb0c7477583ec76",
    "alaw": "3744262935a964765fb694bb0c61be0eb7bb9e343b39d176e6fe9d5201a01116",
}


def fold(data, divisor, previous=0, offset=0):
    """Reflect first differences around 4 kHz with absolute sample parity."""
    import numpy as np
    if divisor not in DIVISORS or not data or len(data) % 2:
        raise ValueError("Invalid folding input")
    x = np.frombuffer(data, dtype="<i2").astype(np.int32)
    delta = np.empty_like(x)
    delta[0] = int(x[0])-previous
    delta[1:] = x[1:]-x[:-1]
    delta[(offset+1) % 2::2] *= -1
    y = x + delta//divisor
    return np.clip(y, -32768, 32767).astype("<i2").tobytes()


def swap(clean, band, start, end):
    if len(clean) % 2 or len(clean) != len(band) or not 0 <= start < end <= len(clean)//2:
        raise ValueError("Unaligned target")
    a, b = 2*start, 2*end
    return (clean[:a]+band[a:b]+clean[b:], band[:a]+clean[a:b]+band[b:])


def fold_stream(data, divisor):
    block = 2**20
    result = bytearray()
    for pos in range(0, len(data), block):
        prev = int.from_bytes(data[pos-2:pos], "little", signed=True) if pos else 0
        result.extend(fold(data[pos:pos+block], divisor, prev, pos//2))
    return result


def long_run(exe, ff, negatives, probes, labels, divisor, dry):
    report = {}
    jobs = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, cases, expected in (("mixed", probes, EXPECTED), ("negative", [], NEGATIVE)):
            clean, targets = soak.assemble(negatives, cases)
            if sha256(clean).hexdigest() != nb.CLEAN[name]:
                raise ValueError("Unexpected source")
            for key, digest in expected.items():
                raw = nb.narrowband(ff, clean, linear=key == "linear")
                if sha256(raw).hexdigest() != digest:
                    raise ValueError("Unexpected converted stream")
                data = fold_stream(raw, divisor)
                tag = name+"_"+key
                report[tag] = dict(samples=len(data)//2, pcm=sha256(data).hexdigest())
                if not dry:
                    jobs[tag] = (pool.submit(soak.run, exe, data, targets, feed_only=True), targets)
        for tag, (job, targets) in jobs.items():
            row = job.result()
            row["delivery"] = soak.delivery_report(row["callbacks"], targets, report[tag]["samples"],
                                                   labels if targets else None)
            report[tag].update(row)
    if jobs and len({tuple(report[tag]["identity"]) for tag in jobs}) != 1:
        raise ValueError("Inconsistent model identity")
    return report


def windows(data, item):
    word, start, stop = item
    left = start//1920*1920-96000
    right = stop+32000
    if left <= 0 or any(right*2 > len(s) for s in data.values()):
        raise ValueError("Incomplete surrounding audio")
    local = (word, start-left, stop-left)
    clean = bytes(data["clean"][2*left:2*right])
    yield "clean", clean, local
    for key in EXPECTED:
        stream = data[key]
        audio = stream[2*left:2*right]
        yield key, audio, local
        target, context = swap(clean, audio, *local[1:])
        yield key+"_target", target, local
        yield key+"_context", context, local
        previous = int.from_bytes(stream[2*left-2:2*left], "little", signed=True)
        for divisor in DIVISORS:
            yield key+f"_fold{divisor}", fold(audio, divisor, previous, left), local


def evaluate(exe, audio, target):
    result = subprocess.run([exe, "--live-delivery"], input=audio, capture_output=True,
                            timeout=30, check=True)
    samples = len(audio)//2
    ids, ends = soak.field.observed_delivery(result, samples, "block")
    row = soak.score(result, samples, [target], require_control=False)
    hits, extras = soak.callback_score(list(zip(ids, ends)), [target], samples)
    return bool(hits), bool(row["missed"]), len(extras), len(row["extras"])


def isolate(audio, start, stop):
    """Keep the source clip on the original frame grid; silence both sides."""
    if not 0 <= start < stop <= len(audio)//2 or len(audio) % 2:
        raise ValueError("Incomplete clip in diagnostic window")
    return bytes(start*2) + audio[start*2:stop*2] + bytes(len(audio)-stop*2)


def negative_control(exe, ff, negatives, arm=None):
    """Reproduce the rejected D=32 A-law false hit without storing speech."""
    clean, _ = soak.assemble(negatives, [])
    if sha256(clean).hexdigest() != nb.CLEAN["negative"]:
        raise ValueError("Changed negative source")
    sample = 37641360
    left = sample//1920*1920 - 96000
    right = sample + 32000
    clips = {"clean": clean[2*left:2*right]}
    boundaries, cursor, source = [], 0, None
    for i, pcm in enumerate(negatives):
        start = cursor
        cursor += len(pcm)//2
        if start < sample <= cursor:
            source = i, start-left, cursor-left
        if left < cursor < right:
            boundaries.append((i, cursor-sample))
    if source is None:
        raise ValueError("Missing negative source")
    for key, digest in NEGATIVE.items():
        data = nb.narrowband(ff, clean, linear=key == "linear")
        if sha256(data).hexdigest() != digest:
            raise ValueError("Changed negative conversion")
        clips[key] = data[2*left:2*right]
        prev = int.from_bytes(data[2*left-2:2*left], "little", signed=True)
        clips[key+"_fold32"] = fold(clips[key], 32, prev, left)
    for key, audio in list(clips.items()):
        clips[key+"_isolated"] = isolate(audio, *source[1:])
    results, model = {}, None
    for key, audio in clips.items():
        oracle = None
        for cmd in ([[exe], arm] if arm else [[exe]]):
            run = subprocess.run([*cmd, "--live-delivery"], input=audio, capture_output=True,
                                 check=True, timeout=60)
            ids, ends = soak.field.observed_delivery(run, right-left, "block")
            current = identity(run)
            if model is not None and current != model:
                raise ValueError("Changed counterexample model or pack")
            model = current
            events = [(word, left+json.loads(line)["end_sample"], left+end)
                      for word, line, end in zip(ids, run.stdout.splitlines(), ends)]
            if oracle is not None and (run.stdout, events) != oracle:
                raise ValueError("ARM counterexample mismatch")
            oracle = run.stdout, events
        results[key] = events
    return dict(left=left, right=right, source=source[0], relative_joins=boundaries,
                events=results, model=model,
                arm_checked=bool(arm), reproduced=results["alaw_fold32"] == [(1, sample, 37641600)])


def contrasts(report, words):
    """Keep opposing changes visible even when the total stays constant."""
    clean = set(report["clean"]["missed"])
    common = set.intersection(*(set(report[k]["missed"]) for k in EXPECTED)) - clean
    by_word = {f"K{word}": {i for i, label in enumerate(words) if label == word}
               for word in (1, 2)}
    output = {"common_new_misses": sorted(common)}
    for key in EXPECTED:
        base = set(report[key]["missed"])
        changes = {}
        for suffix in ("target", "context", *(f"fold{d}" for d in DIVISORS)):
            after = set(report[key+"_"+suffix]["missed"])
            changes[suffix] = {
                name: dict(gained=sorted((base-after) & indices),
                           lost=sorted((after-base) & indices))
                for name, indices in by_word.items()}
        output[key] = changes
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "replay", "ffmpeg"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--long-fold", type=int, choices=DIVISORS,
                        help="Instead run four uninterrupted compensated streams")
    mode.add_argument("--counterexample", action="store_true")
    for arg in ("arm", "qemu", "rootfs"):
        parser.add_argument("--"+arg, type=Path)
    args = parser.parse_args()
    exe = args.replay.resolve(strict=True)
    ff = args.ffmpeg.resolve(strict=True)
    arm = None
    if any((args.arm, args.qemu, args.rootfs)):
        if not (args.counterexample and args.arm and args.qemu and args.rootfs):
            parser.error("Use --arm, --qemu and --rootfs together with --counterexample")
        arm = [args.qemu.resolve(strict=True), "-cpu", "max", "-L",
               args.rootfs.resolve(strict=True), args.arm.resolve(strict=True)]
    def hashes():
        paths = [exe, ff] + ([arm[-1], arm[0]] if arm else [])
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    before = hashes()
    groups, pcm = soak.load(args.root/"himia-hardneg-20260928")
    if args.counterexample:
        result = {} if args.dry_run else negative_control(
            exe, ff, [pcm[n] for names in groups.values() for n in names], arm)
        if hashes() != before:
            raise ValueError("Changed program")
        print(json.dumps(dict(result, artifacts=before, inference=not args.dry_run)))
        return
    probes = [(k, data) for k, data in soak.development_clips(args.root) if k]
    if args.long_fold:
        labels = soak.probe_reviews(probes, nb.reviewed(args.root))
        result = long_run(exe, ff, [pcm[n] for names in groups.values() for n in names],
                          probes, labels, args.long_fold, args.dry_run)
        if hashes() != before:
            raise ValueError("Changed program")
        print(json.dumps(dict(artifacts=before, divisor=args.long_fold,
                              inference=not args.dry_run, runs=result), sort_keys=True))
        return
    clean, targets = soak.assemble([pcm[n] for names in groups.values() for n in names], probes)
    del pcm
    if len(targets) != 70 or sha256(clean).hexdigest() != nb.CLEAN["mixed"]:
        raise ValueError("Unexpected source")
    data = {"clean": clean}
    for key, digest in EXPECTED.items():
        data[key] = nb.narrowband(ff, clean, linear=key == "linear")
        if sha256(data[key]).hexdigest() != digest:
            raise ValueError("Unexpected converted stream")
    report = dict(artifacts=before, targets=len(targets), inference=not args.dry_run)
    if not args.dry_run:
        labels = soak.probe_reviews(probes, nb.reviewed(args.root))
        def run(item):
            return {name: evaluate(exe, audio, target)
                    for name, audio, target in windows(data, item)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(run, targets))
        for key in rows[0]:
            missed = [i for i, row in enumerate(rows) if not row[key][0]]
            report[key] = dict(missed=missed, accepted_missed=[i for i in missed if labels[i]=="accepted"],
                               extras=sum(row[key][2] for row in rows),
                               extra_windows=[i for i, row in enumerate(rows) if row[key][2]],
                               acoustic_extras=sum(row[key][3] for row in rows),
                               disagreement=[i for i, row in enumerate(rows) if row[key][0]==row[key][1]])
        report["contrasts"] = contrasts(report, [k for k, _, _ in targets])
    if hashes() != before:
        raise ValueError("Changed program")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
