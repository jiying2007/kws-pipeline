"""Host-only per-frame WO counterfactuals on motor K2 and splice regressions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import pcr02_r1_voice as v
else:
    import pcr02_r1_voice as v

a = v.a
WIDTH = 256


def mask(default, index=None):
    if default not in (0, 1) or index is not None and not 0 <= index < WIDTH:
        raise ValueError("Invalid frame mask")
    data = bytearray([default]) * WIDTH
    if index is not None:
        data[index] ^= 1
    return bytes(data)


def margin(row):
    if len(row) != 7 or not all(map(math.isfinite, row)):
        raise ValueError("Invalid frame scores")
    k = max(range(5), key=row.__getitem__)
    return [("blank", "ni", "hao", "xiao", "other")[k],
            round(row[5] - row[k], 6), round(row[6] - row[k], 6)]


def probe(exe, pcm, header, default, index=None, trace=False, secondary=False):
    mode = "--secondary" if secondary else "--trace" if trace else "--swap"
    ids, proc = a.run(exe, pcm, mode, header + mask(default, index))
    n = (len(pcm)//2 - 720)//480 + 1
    if not 0 < n <= WIDTH or f"WO_COUNT {n}".encode() not in proc.stderr.splitlines():
        raise ValueError("Incorrect WO frame count")
    rows = [margin(list(map(float, line.split()[1:]))) for line in proc.stderr.splitlines()
            if line.startswith(b"WO_FRAME ")]
    if len(rows) != (n if trace else 0):
        raise ValueError("Incomplete frame trace")
    return ids, proc.stdout, rows


def trial(args, weights, job):
    name, key, indices, pcm, label = job
    base = weights[indices, "varied"]
    wo = v.single_rows(base, weights[indices, "focused"])["wo"]
    header = base + wo[141*8:]
    if args.secondary:
        old, _ = a.run(args.probe, pcm, "--adapt", base)
        new, _, _ = probe(args.swap, pcm, header, 0, secondary=True)
        detail = [key, old, new] if old != new else None
        return name, label, old, new, detail
    old, _, _ = probe(args.swap, pcm, header, 0)
    new, _, _ = probe(args.swap, pcm, header, 1)
    if old == new:
        return name, label, old, new, None
    for buf, state in ((base, 0), (wo, 1)):
        _, ref = a.run(args.probe, pcm, "--adapt", buf)
        _, out, rows = probe(args.swap, pcm, header, state, trace=True)
        if ref.stdout != out:
            raise ValueError("Single-row replay mismatch")
    changes = []
    for i, scores in enumerate(rows):
        forward = probe(args.swap, pcm, header, 0, i)[0] == new
        reverse = probe(args.swap, pcm, header, 1, i)[0] == old
        if forward or reverse:
            changes.append([i, int(forward), int(reverse), *scores])
    return name, label, old, new, [key, old, new, len(rows), changes]


def scene_group(name, replica, full_fit):
    if not full_fit:
        return name
    return ("extra/" if replica >= 2 else "initial/") + name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "probe", "swap"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--secondary", action="store_true",
                        help="Evaluate rank-preserving WO boosts on the whole scene grid")
    parser.add_argument("--full-fit", action="store_true",
                        help="Use one full-data model, with two additional scene replicas")
    args = parser.parse_args()
    if args.full_fit and not args.secondary:
        parser.error("--full-fit requires --secondary")
    raw = a.verified(args.model, a.MODEL)
    train, test, groups = v.sources(args.root)
    controls = v.full_controls(args.root, train)
    full = tuple(i for i, *_ in train)
    if args.full_fit:
        groups = {voice: full for voice in groups}
    fit, _ = v.schedule(train, test, 0)
    fit = v.focus_motor(train, fit)
    motor = {}
    for rep in range(4 if args.full_fit else 2):
        _, cases = v.schedule(train, test, rep)
        for (i, name, seed), job in cases.items():
            if args.secondary or (name == "motor" and test[i][1] == 2):
                motor[rep, i, name, seed] = job
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.probe, args.swap)]
    result = dict(binaries=hashes(), dry_run=args.dry_run, scene_cases=len(motor)*3,
                  secondary=args.secondary, full_fit=args.full_fit, raw=64 if args.secondary else 0,
                  splices=(len(controls)-64)*30)
    if args.dry_run:
        print(json.dumps(result))
        return
    if sys.byteorder != "little":
        raise ValueError("Little endian required")
    with ProcessPoolExecutor(max_workers=4) as pool:
        views = dict(zip(fit, pool.map(v.render, fit.values())))
        rendered = dict(zip(motor, pool.map(v.render, motor.values())))
    if set(views.values()) & set(rendered.values()):
        raise ValueError("Augmentation overlap")
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights, _ = v.train_heads(torch, raw, args.probe, train, groups, views, ("varied", "focused"))
    result["full_wo"] = sha256(v.single_rows(weights[full, "varied"],
                                            weights[full, "focused"])["wo"]).hexdigest()
    def jobs():
        for (rep, i, name, seed), clip in rendered.items():
            for ms in (0, 10, 20):
                yield (scene_group(name, rep, args.full_fit), (rep, i, seed, ms),
                       groups[test[i][0]], a.padded(clip, ms), test[i][1])
        if args.secondary:
            for j, (name, label, clip) in enumerate(controls[:64]):
                yield name, (j,), full, clip, label
        for j, (name, _, clip) in enumerate(controls[64:]):
            for ms in range(30):
                yield name, (j, ms), full, a.padded(clip, ms), 0
    totals, changes = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, label, old, new, detail in pool.map(lambda j: trial(args, weights, j), jobs()):
            if args.secondary:
                name = f"{name}/{label}"
            totals.setdefault(name, Counter()).update(a.compare(label, old, new))
            if detail:
                changes.append([name, *detail])
    if hashes() != result["binaries"]:
        raise ValueError("Binary drift")
    print(json.dumps(dict(result, totals=totals, changes=changes), sort_keys=True))


if __name__ == "__main__":
    main()
