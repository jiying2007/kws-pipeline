"""Compare six pinned row ablations on identical rendered PCM and splice controls."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_k2_rooms as rooms
else:
    import pcr02_r1_k2_rooms as rooms

s = rooms.s
MODELS = {
    "base": s.t.FOLDED,
    "guard": s.LATE_FIT,
    "guard_wo": "3dea319095fb93ed995e3dc23758465a1874ef3eb3bbeeb802ccaf18fcf858a9",
    "guard_xiao": "e3a814d3d536f149bf318b009c6c8b67216a7c2a778dc8f0bb44e3bc5c20b30d",
    "raw": "e80bc4a777f3af5802ef27b2ad73107be3421b62df4b2dd7898c0df46e785d07",
    "raw_wo": "da30992ac1bd67089fa5f51d4f8c00496ae8f42c2ac24ea20b9284e96e5d7e1e",
    "raw_xiao": s.RAW_XIAO,
}
RENDER = "fd0d2d9f0f8d0c8a13540853815f917e92031f333666f069c0616b39233b1094"


def jobs(root, controls):
    train = s.v.sources(root)[0]
    if controls:
        for group, word, pcm in s.v.full_controls(root, train)[64:]:
            yield group, word, pcm, None, [(ms, 0) for ms in range(30)]
        return
    cases = rooms.select(s.a.load(root)[0], s.a.reviewed(root), train, dual=True)
    if Counter(g for g, _, _ in cases.values()) != {
            "scene0": 8, "scene1": 2, "scene2": 4, "extra0": 8, "extra1": 7, "extra2": 12}:
        raise ValueError("Unexpected dual source split")
    for shift, seed in enumerate(range(922201, 922207), 1):
        for _, (group, label, pcm) in sorted(cases.items()):
            yield group, label, pcm, seed, rooms.rooms.offsets(shift)


def measure(label, events):
    old = events["base"]
    counts = {name: s.t.metrics(label, old, new) for name, new in events.items()}
    # Preserve the exact joint outcome. A wrong or duplicated keyword counts as a miss.
    flags = {name: int([e[0] for e in seq] == [label] if label else bool(seq))
             for name, seq in events.items()}
    mask = "".join(str(flags[name]) for name in MODELS)
    return counts, mask


def evaluate(task):
    paths, (group, label, pcm, seed, offsets) = task
    if seed is not None:
        pcm = s.v.render((pcm, seed, s.v.FIXED))
    totals = defaultdict(Counter)
    joint = Counter()
    for ms, shift in offsets:
        clip = bytes(2*shift) + s.a.padded(pcm, ms)
        events = {}
        for name, model in MODELS.items():
            ids, proc = s.a.run(paths[name], clip, expected_model=model)
            if s.t.identity(proc) != (model, s.t.PACK):
                raise ValueError("Unexpected replay identity")
            events[name] = s.t.bounds(proc, ids)
        stats, mask = measure(label, events)
        joint[mask] += 1
        for name, counts in stats.items():
            totals[name].update(counts)
    return group, sha256(pcm).digest(), totals, joint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for name in MODELS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in MODELS}
    def hashes():
        return {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    binaries = hashes()
    if len(set(binaries.values())) != len(MODELS):
        parser.error("Use distinct builds")
    tasks = [(paths, job) for job in jobs(args.root, args.controls)]
    planned = sum(len(job[-1]) for _, job in tasks)
    if planned != (1200 if args.controls else 2952):
        raise ValueError("Incomplete controls")
    report = dict(binaries=binaries, order=list(MODELS), planned=planned, dry_run=args.dry_run)
    if not args.dry_run:
        digest = sha256()
        totals = defaultdict(lambda: defaultdict(Counter))
        joint = defaultdict(Counter)
        with ProcessPoolExecutor(4) as pool:
            for group, raw, stats, masks in pool.map(evaluate, tasks):
                digest.update(raw)
                joint[group].update(masks)
                for name, counts in stats.items():
                    totals[group][name].update(counts)
        if not args.controls and digest.hexdigest() != RENDER:
            raise ValueError("Room render drift")
        if hashes() != binaries or sum(sum(c.values()) for c in joint.values()) != planned:
            raise ValueError("Binary drift or missing outcomes")
        report.update(render_sha256=digest.hexdigest(), totals=totals, joint=joint)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
