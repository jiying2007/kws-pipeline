"""Isolate sparse reflections and synthetic motor noise on paired far-field PCM."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import random
import struct
import sys
from pathlib import Path

if __package__:
    from .pcr02_r1_scenes import SOURCES, load, verified, replay
else:
    from pcr02_r1_scenes import SOURCES, load, verified, replay

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
try:
    import acoustic_scene as ac
finally:
    sys.path.pop(0)


def render(pcm, seed):
    """Use the renderer's exact noise draw for both paths, at matched per-path SNR."""
    samples = list(struct.unpack(f"<{len(pcm)//2}h", pcm))
    rng = random.Random(seed)
    left, right, meta = ac._simulated_rir(samples, distance_m=4.0, azimuth_deg=-90.0,
                                         rt60_s=0.7, mic_spacing_m=0.06, rng=rng)
    count = max(len(left), len(right))
    noise_state = rng.getstate()
    direct = []
    for sign in (-1, 1):
        delay = (4.0 / ac.SPEED_OF_SOUND_MPS + sign * 0.5 * (-0.06 / ac.SPEED_OF_SOUND_MPS))
        wave = ac._delay(samples, delay * ac.SAMPLE_RATE_HZ)
        direct.append([x * meta["direct_gain"] for x in wave])
    variants = {}
    for path, channels in (("direct", direct), ("room", (left, right))):
        for snr in (None, 5):
            a, b = [ch + [0.0] * (count-len(ch)) for ch in channels]
            if snr is not None:
                rng.setstate(noise_state)
                ac._add_noise_and_playback(a, b, snr_db=snr, noise_name="motor",
                                           playback_sir_db=None, rng=rng)
            mono, _ = ac.afe_proxy(*ac._normalize_pair(a, b), azimuth_deg=-90.0,
                                   mic_spacing_m=0.06)
            variants[path + ("_motor" if snr else "")] = struct.pack(f"<{len(mono)}h", *mono)
    if len(set(map(len, variants.values()))) != 1:
        raise ValueError("Unmatched scene lengths")
    return variants


def prepare(root, seed_delta, cross_k2=False):
    clean, scenes = load(root)
    directory, digest = SOURCES[0]
    manifest = verified(root / directory / "references.jsonl", digest)
    rows = [json.loads(line) for line in manifest.splitlines()]
    seeds = {r["clean_sha256"]: r["scene_seed"] for r in rows if r["scene_id"] == "far_motor"}
    if seeds.keys() != clean.keys():
        raise ValueError("Unmatched scene seeds")
    cases = []
    k2 = [(j, key) for j, (key, (word, _)) in enumerate(clean.items()) if word == 2]
    for i, (key, (word, source)) in enumerate(clean.items()):
        variants = render(source, seeds[key])
        if variants["room_motor"] != scenes["far_motor"][key]:
            raise ValueError(f"Scene replay drift at source {i}")
        if cross_k2 and word != 2:
            continue
        for j, other in (k2 if cross_k2 else [(i, key)]):
            seed = seeds[other] + seed_delta
            result = variants if seed == seeds[key] else render(source, seed)
            cases.append((i, j, word, result))
    return len(clean), cases


def summarize(rows, offsets):
    totals = {name: Counter() for name in ("direct", "direct_motor", "room", "room_motor")}
    pairs = {}
    details = []
    for i, j, word, scores in rows:
        if scores.keys() != totals.keys() or any(not v <= set(offsets) for v in scores.values()):
            raise ValueError("Unpaired conditions or offset")
        counts = {}
        for name, correct in scores.items():
            counts[name] = len(correct) if word else len(offsets) - len(correct)
            totals[name][("negative_triggers", "k1", "k2")[word]] += counts[name]
        details.append(dict(index=i, seed_index=j, word=word, **counts))
        for a, b in (("direct", "room"), ("direct_motor", "room_motor"),
                     ("direct", "direct_motor"), ("room", "room_motor")):
            change = pairs.setdefault(a + "_to_" + b, {})
            key = ("negative", "k1", "k2")[word]
            change.setdefault(key, Counter()).update(fixed=len(scores[b]-scores[a]),
                                                       regressed=len(scores[a]-scores[b]))
    return dict(totals=totals, paired=pairs, sources=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--seed-delta", type=int, default=0)
    parser.add_argument("--cross-k2", action="store_true",
                        help="Cross each K2 source with each K2 room seed, excluding other labels")
    parser.add_argument("--full", action="store_true", help="Sweep all 30 offsets instead of 0, 10 and 20 ms")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.replay:
        parser.error("Specify --replay")
    checked, cases = prepare(args.root, args.seed_delta, args.cross_k2)
    offsets = list(range(0, 30, 1 if args.full else 10))
    digest = sha256()
    for _, _, _, variants in cases:
        for data in variants.values():
            digest.update(sha256(data).digest())
    report = dict(verified=checked, cases=len(cases), cross_k2=args.cross_k2,
                  pcm_set=digest.hexdigest(), offsets=offsets,
                  seed_delta=args.seed_delta, inference=not args.dry_run)
    if not args.dry_run:
        exe = args.replay.resolve(strict=True)
        report["binary"] = sha256(exe.read_bytes()).hexdigest()

        def probe(case):
            i, j, word, variants = case
            scores = {}
            for name, pcm in variants.items():
                scores[name] = {ms for ms in offsets if
                                replay(exe, bytes(32*(600+ms)) + pcm + bytes(8000))
                                == ([word] if word else [])}
            return i, j, word, scores

        with ThreadPoolExecutor(3) as pool:
            report.update(summarize(pool.map(probe, cases), offsets))
        if sha256(exe.read_bytes()).hexdigest() != report["binary"]:
            raise ValueError("Replay changed during experiment")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
