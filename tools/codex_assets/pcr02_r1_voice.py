"""Voice-disjoint R1 classifier adaptation, fixed room grid and host-only paired replay."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

if __package__:
    from . import pcr02_r1_adapt as a
    from .pcr02_r1_motor import ac
    from .pcr02_r1_inner import splices
else:
    import pcr02_r1_adapt as a
    from pcr02_r1_motor import ac
    from pcr02_r1_inner import splices

FIXED = (4, -90, 0.7, 5, "motor")
VARIED = ((2, 0, 0.35, 12, "fan"), (4, 60, 0.65, 6, "motor"),
          (3, -45, 0.5, 8, "media"), (5, 90, 0.8, 4, "motor"))
TEST = {"motor": FIXED, "fan": (3.5, -30, 0.55, 8, "fan"),
        "media": (4.5, 30, 0.75, 6, "media"), "white": (4, 0, 0.6, 7, "white")}


def render(job):
    pcm, seed, (distance, angle, rt, snr, noise) = job
    samples = list(struct.unpack(f"<{len(pcm)//2}h", pcm))
    scene = dict(distance_m=distance, azimuth_deg=angle, rt60_s=rt,
                 snr_db=snr, noise_profile=noise)
    mono, _ = ac.render_scene(samples, scene, seed=seed, afe={"backend": "proxy"})
    return struct.pack(f"<{len(mono)}h", *mono)


def folds(train, test):
    if {p for _, _, _, p in train} & {p for _, _, p in test}:
        raise ValueError("Train/test PCM overlap")
    groups = {}
    for voice, _, _ in test:
        indices = tuple(i for i, v, _, _ in train if v != voice)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("Invalid fit indices")
        groups[voice] = indices
    return groups


def sources(root):
    train, _ = a.corpus(root)
    clean, _ = a.load(root)
    raw = a.verified(root / a.SOURCES[0][0] / "references.jsonl", a.SOURCES[0][1])
    voices = {r["clean_sha256"]: r["speaker_id"] for r in map(json.loads, raw.splitlines())
              if r["scene_id"] == "far_motor"}
    test = [(voices[k], w, p) for k, (w, p) in clean.items()]
    groups = folds(train, test)
    if len(groups) != 5 or len(set(groups.values())) != 4:
        raise ValueError("Unexpected voice split")
    for v in groups:
        if Counter(w for voice, w, _ in test if voice == v) != {0: 2, 1: 1, 2: 1}:
            raise ValueError("Unbalanced test voice")
    return train, test, groups


def schedule(train, test, replica):
    if len({row[0] for row in train}) != len(train):
        raise ValueError("Duplicate training index")
    fit, trial = {}, {}
    for rank, (i, _, _, pcm) in enumerate(train):
        for n in range(2):
            seed = 810000 + i*2 + n
            fit[i, "fixed", n] = pcm, seed, FIXED
            fit[i, "varied", n] = pcm, seed, VARIED[(rank + 2*n) % len(VARIED)]
    for index, (_, _, pcm) in enumerate(test):
        for k, (name, scene) in enumerate(TEST.items()):
            for n in range(2):
                seed = 820000 + replica*10000 + index*8 + k*2 + n
                trial[index, name, n] = pcm, seed, scene
    fit_seeds = {job[1] for job in fit.values()}
    trial_seeds = {job[1] for job in trial.values()}
    if fit_seeds & trial_seeds or len(trial_seeds) != len(trial) or len(fit_seeds)*2 != len(fit):
        raise ValueError("Seed schedule collision")
    return fit, trial


def focus_motor(train, fit):
    """Replace the fixed arm with a paired intervention on K2 only."""
    rooms = ((3.8, -75, 0.65, 6, "motor"), (4.2, -105, 0.75, 5, "motor"))
    jobs = {}
    for i, _, seq, _ in train:
        for n, room in enumerate(rooms):
            key = i, "varied", n
            pcm, seed, scene = fit[key]
            jobs[key] = fit[key]
            jobs[i, "focused", n] = pcm, seed, room if seq == a.LABELS["小窝小窝"] else scene
    return jobs


def single_rows(varied, focused):
    size = 141 * 8
    if len(varied) != 2 * size or len(focused) != 2 * size:
        raise ValueError("Invalid residual rows")
    return {"xiao": focused[:size] + varied[size:], "wo": varied[:size] + focused[size:]}


def negative_frames(cache, indices):
    # Only clean training negatives, never held-out voices or evaluation splices.
    return [cache[i, kind][0] for i in indices
            if cache[i, "anchor"][2] in (a.LABELS["窝小窝"], a.LABELS["你好你好"])
            for kind in ("anchor", "clean")]


def constrain(torch, varied, focused, frames):
    """Penalize movement of both token scores on negative training frames."""
    if not frames:
        raise ValueError("Missing training negatives")
    def rows(buf):
        return torch.frombuffer(bytearray(buf), dtype=torch.float64).reshape(2, 141)
    base = rows(varied)
    change = rows(focused) - base
    x = torch.cat(frames)
    gram = x.T @ x
    scale = gram.trace() / (10 * gram.size(0))
    if not scale.isfinite() or scale <= 0:
        raise ValueError("Invalid negative features")
    system = torch.eye(141, dtype=x.dtype) + gram / scale
    adjusted = torch.linalg.solve(system, change.T).T
    before, after = [(x @ d.T).square().mean().sqrt().item() for d in (change, adjusted)]
    if not adjusted.isfinite().all() or not after <= before + 1e-12:
        raise ValueError("Negative constraint failed")
    buf = (base + adjusted).numpy().astype("<f8").tobytes()
    return buf, dict(sha256=sha256(buf).hexdigest(), frames=len(x), rms=[before, after])


def train_heads(torch, raw, probe, train, groups, views, methods=("fixed", "varied"),
                guard=False):
    head = a.classifier(torch, bytearray(raw))
    cache = {}
    for i, _, seq, pcm in train:
        def extract(p):
            return (*a.features(torch, head, probe, p), seq)
        cache[i, "anchor"] = extract(pcm)
        cache[i, "clean"] = extract(a.padded(pcm))
        for method in methods:
            for n in range(2):
                cache[i, method, n] = extract(a.padded(views[i, method, n]))
    weights, stats = {}, {}
    for fold, indices in enumerate(sorted(set(groups.values()))):
        for method in methods:
            anchors = [cache[i, "anchor"] for i in indices]
            samples = anchors + [cache[i, "clean"] for i in indices]
            samples += [cache[i, method, n] for i in indices for n in range(2)]
            weights[indices, method], stats[f"{fold}/{method}"] = a.fit(torch, samples, anchors)
        if guard:
            weights[indices, "guarded"], stats[f"{fold}/guarded"] = constrain(
                torch, weights[indices, "varied"], weights[indices, "focused"],
                negative_frames(cache, indices))
    return weights, stats


def full_controls(root, train):
    # These are development regressions, not part of voice-disjoint scoring.
    cases = [("raw64", w, p) for w, p in a.inputs(root).values()]
    cases += [("splice", w, p) for _, _, w, p in splices(root)]
    cases += [("trim", w, p) for _, _, w, p in splices(root, True)]
    if len(cases) != 104 or {p for _, _, _, p in train} & {p for _, _, p in cases}:
        raise ValueError("Invalid full-fit controls")
    return cases


def experiment(args, raw, train, test, groups, fit, trial, controls):
    with ProcessPoolExecutor(max_workers=4) as pool:
        augmented = dict(zip(fit, pool.map(render, fit.values())))
        evaluated = dict(zip(trial, pool.map(render, trial.values())))
    if set(augmented.values()) & set(evaluated.values()):
        raise ValueError("Augmented PCM leakage")
    import torch
    if sys.byteorder != "little":
        raise ValueError("Little-endian host required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    methods = ("varied", "focused") if args.focus_motor else ("fixed", "varied")
    weights, stats = train_heads(torch, raw, args.probe, train, groups, augmented, methods,
                                 args.guard_negatives)
    if args.guard_negatives:
        methods += ("guarded",)
    if args.single_rows:
        for fold, indices in enumerate(sorted(set(groups.values()))):
            for name, buf in single_rows(weights[indices, "varied"],
                                         weights[indices, "focused"]).items():
                weights[indices, name] = buf
                stats[f"{fold}/{name}"] = {"sha256": sha256(buf).hexdigest()}
        methods += ("xiao", "wo")
    if controls:
        cases = [(i, name, p) for i, (name, _, p) in enumerate(controls)]
    else:
        cases = [(i, "raw", p) for i, (_, _, p) in enumerate(test)]
        cases += [(i, "clean", p) for i, (_, _, p) in enumerate(test)]
        cases += [(i, name, p) for (i, name, _), p in evaluated.items()]
    def evaluate(job):
        i, name, clip, ms = job
        voice, label, _ = ("all", controls[i][1], clip) if controls else test[i]
        pcm = clip if name in ("raw", "raw64") else a.padded(clip, ms)
        old, ref = a.run(args.baseline, pcm)
        if ms == 0:
            _, zero = a.run(args.probe, pcm, "--adapt", bytes(282*8))
            if zero.stdout != ref.stdout:
                raise ValueError("Unmatched replay")
        rows = {}
        for method in methods:
            buf = weights[groups[voice], method]
            ids, _ = a.run(args.probe, pcm, "--adapt", buf)
            rows[method] = a.compare(label, old, ids)
            if args.focus_motor and method == "varied":
                old = ids
        return name, label, voice, rows

    totals, per_voice = defaultdict(Counter), defaultdict(Counter)
    def offsets(name):
        if name in ("raw", "raw64"):
            return (0,)
        return range(30) if controls else (0, 10, 20)
    jobs = ((i, name, clip, ms) for i, name, clip in cases for ms in offsets(name))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, label, voice, rows in pool.map(evaluate, jobs):
            for method, counts in rows.items():
                totals[f"{method}/{name}/{label}"].update(counts)
                if name in TEST:
                    key = f"{method}/{sorted(groups).index(voice)}/{label}"
                    per_voice[key].update(counts)
    def digest(data):
        return sha256(b"".join(sha256(v).digest() for v in data.values())).hexdigest()
    return dict(torch=torch.__version__, fit=stats, fit_pcm=digest(augmented),
                test_pcm=digest({i: p for i, _, p in cases} if controls else evaluated), totals=totals,
                voice_delta={k: [v["gain"], v["loss"], v["added"]] for k, v in per_voice.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "baseline", "probe"):
        parser.add_argument("--" + key, type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replica", type=int, choices=(0, 1), default=0)
    modes.add_argument("--full-controls", action="store_true",
                       help="Test full-fit heads on unpadded and synthetic near-word regressions")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--focus-motor", action="store_true",
                        help="Compare K2 motor training directly against varied training")
    parser.add_argument("--guard-negatives", action="store_true",
                        help="Add a third arm preserving varied scores on training negatives")
    parser.add_argument("--single-rows", action="store_true",
                        help="Isolate the motor update to the XIAO or WO row")
    args = parser.parse_args()
    if args.single_rows and (not args.focus_motor or args.guard_negatives):
        parser.error("--single-rows requires --focus-motor without --guard-negatives")
    if args.guard_negatives and not args.focus_motor:
        parser.error("--guard-negatives requires --focus-motor")
    raw = a.verified(args.model, a.MODEL)
    train, test, groups = sources(args.root)
    fit, trial = schedule(train, test, args.replica)
    if args.focus_motor:
        fit = focus_motor(train, fit)
    controls = full_controls(args.root, train) if args.full_controls else []
    if controls:
        groups = {"all": tuple(i for i, *_ in train)}
        trial = {}
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.baseline, args.probe)]
    keys = sorted(set(groups.values()))
    report = dict(dry_run=args.dry_run, replica=args.replica, binaries=hashes(),
                  voice_fold=[keys.index(groups[v]) for v in sorted(groups)],
                  fit_sizes=list(map(len, keys)), training_views=len(fit), test_views=len(trial),
                  full_controls=len(controls))
    if not args.dry_run:
        report.update(experiment(args, raw, train, test, groups, fit, trial, controls))
        if hashes() != report["binaries"]:
            raise ValueError("Executable drift")
    if args.focus_motor:
        report["comparisons"] = {"varied": "original", "focused": "varied"}
        if args.guard_negatives:
            report["comparisons"]["guarded"] = "varied"
        if args.single_rows:
            report["comparisons"].update(xiao="varied", wo="varied")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
