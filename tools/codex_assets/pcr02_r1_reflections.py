"""Compare delayed reflections at fixed motor waveform and absolute noise level."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import struct

if __package__:
    from . import pcr02_r1_far_k2 as far
    from . import pcr02_r1_k2_rooms as k
    from .pcr02_r1_motor import ac, SOURCES, verified
else:
    import pcr02_r1_far_k2 as far
    import pcr02_r1_k2_rooms as k
    from pcr02_r1_motor import ac, SOURCES, verified

s = k.s


def render(pcm, seed):
    samples = list(struct.unpack(f"<{len(pcm)//2}h", pcm))
    output = {}
    for mode, window in (("full", None), ("early", (0, .05)), ("late", (.05, 1)),
                         ("direct", (0, .001))):
        rng = random.Random(seed)
        a, b, _ = ac._simulated_rir(samples, distance_m=4, azimuth_deg=-90, rt60_s=.7,
                                    mic_spacing_m=.06, rng=rng, reflection_window_s=window)
        count = max(len(a), len(b))
        a.extend([0.] * (count-len(a)))
        b.extend([0.] * (count-len(b)))
        if mode == "full":
            state = rng.getstate()
            left, right = a.copy(), b.copy()
            ac._add_noise_and_playback(a, b, snr_db=5, noise_name="motor",
                                       playback_sir_db=None, rng=rng)
            noise = [[x-y for x, y in zip(after, before)]
                     for after, before in ((a, left), (b, right))]
        else:
            if rng.getstate() != state or len(noise[0]) != count:
                raise ValueError("Mismatched reflection controls")
            for channel, residual in zip((a, b), noise):
                for j, value in enumerate(residual):
                    channel[j] += value
        mono, _ = ac.afe_proxy(*ac._normalize_pair(a, b), azimuth_deg=-90, mic_spacing_m=.06)
        output[mode] = struct.pack(f"<{len(mono)}h", *mono)
    if output["full"] != s.v.render((pcm, seed, s.v.FIXED)):
        raise ValueError("Full scene mismatch")
    return output


def evaluate(job):
    exe, group, key, word, pcm, seed, reference, offsets = job
    clips = render(pcm, seed)
    if reference is not None and clips["full"] != reference:
        raise ValueError("Stored reference drift")
    counts = Counter()
    digest = sha256()
    for clip in clips.values():
        digest.update(sha256(clip).digest())
    for ms in offsets:
        hits = {}
        for mode, clip in clips.items():
            ids, proc = s.a.run(exe, s.a.padded(clip, ms), expected_model=s.t.FOLDED)
            if s.t.identity(proc) != (s.t.FOLDED, s.t.PACK):
                raise ValueError("Wrong model or pack")
            hits[mode] = ids == [word] if word else bool(ids)
            counts[mode] += hits[mode]
            counts[mode + "_wrong"] += int(bool(ids) and word and ids != [word])
        counts["n"] += 1
        for mode in ("early", "late", "direct"):
            counts[mode + "_gain"] += hits[mode] and not hits["full"]
            counts[mode + "_loss"] += hits["full"] and not hits[mode]
    return group, key, counts, digest.digest()


def jobs(root, exe, transfer):
    clean, scenes = s.a.load(root)
    rows = s.a.reviewed(root)
    if transfer:
        cases = k.select(clean, rows, s.v.sources(root)[0])
        if Counter(g for g, _, _ in cases.values()) != {"extra": 12, "scene": 4, "negative": 8}:
            raise ValueError("Unexpected transfer split")
        previous = k.rooms.seeds(k.rooms.sources(root)[0])
        seeds = k.transfer_seeds(previous + k.rooms.phase_rooms(previous))
        for seed in seeds:
            for key, (group, word, pcm) in sorted(cases.items()):
                yield exe, group, str(seed), word, pcm, seed, None, range(0, 30, 10)
    else:
        directory, digest = SOURCES[0]
        manifest = verified(root / directory / "references.jsonl", digest)
        seeds = {r["clean_sha256"]: r["scene_seed"] for r in map(json.loads, manifest.splitlines())
                 if r["scene_id"] == "far_motor"}
        verdict = {p: v for _, _, w, p, v in rows if w == 2}
        for i, (key, (word, pcm)) in enumerate(clean.items()):
            group = ("negative", "k1", "k2")[word]
            if word == 2:
                group += "_" + verdict[pcm]
            yield exe, group, str(i), word, pcm, seeds[key], scenes["far_motor"][key], range(30)


def contextual(root, exe, tasks):
    clean, scenes = s.a.load(root)
    probes, meta = far.plans(clean, scenes["far_motor"])
    data, targets = far.assemble(far.negatives(root), probes["far"])
    if sha256(data).hexdigest() != far.FAR or len(targets) != 150:
        raise ValueError("Unexpected continuous input")
    variants = {int(key): render(pcm, seed)
                for _, _, key, word, pcm, seed, _, _ in tasks if word == 2}

    def probe(i):
        word, start, stop = targets[i]
        key = meta[i][1]
        clips = variants[key]
        if word != 2 or clips["full"] != data[start*2:stop*2]:
            raise ValueError("Insertion mismatch")
        matches = {}
        for mode, clip in clips.items():
            audio, target = far.crop(data, start, stop, clip)
            result, events = far.delivery(exe, audio)
            bounds = far.bounds(result, [w for w, _ in events])
            matches[mode] = bool(far.hits(bounds, [target]))
        return i, key, matches

    missed, totals = [], defaultdict(Counter)
    indices = [i for i, (word, _) in enumerate(meta) if word == 2]
    if len(indices) != 75:
        raise ValueError("Missing K2 placements")
    with ThreadPoolExecutor(4) as pool:
        for i, key, matches in pool.map(probe, indices):
            if not matches["full"]:
                missed.append(i)
            totals[key].update(matches)
    return dict(pcm=far.FAR, missed=missed, totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--transfer", action="store_true")
    group.add_argument("--contextual", action="store_true",
                       help="Replay K2 at the 75 long-stream placements with six seconds of history")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    tasks = list(jobs(args.root, args.replay, args.transfer))
    binary = sha256(args.replay.read_bytes()).hexdigest()
    planned = sum(len(t[-1]) for t in tasks)
    if planned != (1080 if args.transfer else 600):
        raise ValueError("Unexpected trial count")
    report = dict(binary=binary, windows=planned, transfer=args.transfer, dry_run=args.dry_run)
    if args.contextual:
        report.update(contextual=True, windows=75)
        if not args.dry_run:
            report.update(contextual(args.root, args.replay, tasks))
            if binary != sha256(args.replay.read_bytes()).hexdigest():
                raise ValueError("Binary drift")
    elif not args.dry_run:
        totals, details = defaultdict(Counter), defaultdict(Counter)
        digest = sha256()
        with ProcessPoolExecutor(4) as pool:
            for group, key, counts, raw in pool.map(evaluate, tasks):
                totals[group].update(counts)
                details[group + "/" + key].update(counts)
                digest.update(raw)
        if binary != sha256(args.replay.read_bytes()).hexdigest():
            raise ValueError("Binary drift")
        report.update(totals=totals, digest=digest.hexdigest(),
                      details={key: [row[x] for x in ("full", "early", "late", "direct")]
                               for key, row in details.items()})
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
