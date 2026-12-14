"""Host-only K1 one-frame advance study. No feature or model export."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from io import BytesIO
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_room_pack as room_pack
    from . import pcr02_r1_delivery_clock as clock
    from . import pcr02_r1_forecast as forecast
    from . import pcr02_r1_tempo_pack as pack
else:
    import pcr02_r1_room_pack as room_pack
    import pcr02_r1_delivery_clock as clock
    import pcr02_r1_forecast as forecast
    import pcr02_r1_tempo_pack as pack

fit = pack.fit
adapt = fit.s.a


def study(exe, pcm, row=None):
    mode = "--tempo-features" if row is None else "--suffix-live"
    _, proc = adapt.run(exe, pcm, mode, row or b"", expected_model=pack.PACK)
    if clock.pending.identity(proc) != (pack.PACK, fit.s.t.PACK):
        raise ValueError("Unexpected study identity")
    lines = proc.stderr.splitlines()
    counts, = [line.split()[1:] for line in lines if line.startswith(b"TEMPO_COUNTS ")]
    frames, eligible, changed = map(int, counts)
    if frames != (len(pcm)//2-720)//480+1 or not 0 <= eligible == changed <= frames:
        raise ValueError("Unexpected frame coverage")
    words, ends = clock.field.observed_delivery(proc, len(pcm)//2, "block")
    if row is not None:
        return proc, list(zip(words, ends)), changed
    values = [list(map(float, line.split()[1:])) for line in lines if line.startswith(b"TEMPO_FRAME ")]
    if len(values) != frames or any(len(v) != 142 or v[0] not in (0, 1) for v in values):
        raise ValueError("Incomplete feature rows")
    return values, trace(proc)


def trace(proc):
    return [tuple(map(int, line.split()[1:])) for line in proc.stderr.splitlines()
            if line.startswith(b"R1_BOUNDS ")]


def train(torch, exe, root, corpus, guard=(), protect=()):
    raw = adapt.verified(root / "r1-input-3656b28/model-int8.r1hq8", adapt.MODEL)
    original = fit.project(raw, bytes(2256))
    _, _, bias, weights = adapt.classifier(torch, bytearray(raw))
    data, labels, priorities = [], [], []
    for _, _, seq, pcm in corpus:
        if seq[0] != 1:
            continue
        for phase in (0, 10, 20):
            rows, bounds = study(exe, bytes(phase*32)+pcm+bytes(16000))
            values = torch.tensor(rows, dtype=torch.float64)
            mask = values[:, 0] == 1
            x = values[:, 2:]
            desired = torch.zeros_like(values[:, 0])
            importance = torch.ones_like(desired)
            # Keep the classifier unchanged outside the preceding WO frame.
            if seq[-1] == 4 and len(bounds) == 1 and bounds[0][0] == 1:
                j = bounds[0][2] - 1
                if j > 0 and mask[j]:
                    logits = weights @ x[j] + bias[list(adapt.KEEP)]
                    rival = torch.maximum(logits[:4].max(), values[j, 1])
                    desired[j] = (rival + 1 - logits[4]).clamp(min=0, max=8)
                    importance[j] = 32
            data.append(torch.cat((x[mask], torch.ones_like(desired[mask, None])), 1))
            labels.append(desired[mask])
            priorities.append(importance[mask])
    for positive, pcm in ([(False, p) for _, p, _ in guard] +
                          [(True, p) for _, _, _, p in protect]):
        rows, _ = study(exe, pcm)
        values = torch.tensor(rows, dtype=torch.float64)
        x = values[values[:, 0] == 1, 2:]
        logits = x @ weights.T + bias[list(adapt.KEEP)]
        rival = torch.maximum(logits[:, :4].amax(1), values[values[:, 0] == 1, 1])
        margin = logits[:, 4] - rival
        # Hold the original WO scores near competing peaks on matched positives.
        desired = torch.zeros_like(margin) if positive else (-1-margin).clamp(min=-6, max=0)
        data.append(torch.cat((x, torch.ones_like(desired[:, None])), 1))
        labels.append(desired)
        priorities.append(torch.where(margin >= -5, 16., 1.).double())
    x, y, w = map(torch.cat, (data, labels, priorities))
    if not (y > 0).any():
        raise ValueError("No earlier positive frames")
    # Ridge regression on the residual, including its bias. No changes to the trunk.
    weighted = x.T * w
    delta = torch.linalg.solve(weighted @ x + 1000*torch.eye(141, dtype=x.dtype), weighted @ y)
    if not delta.isfinite().all():
        raise ValueError("Nonfinite fit")
    row = fit.project(raw, bytes(141*8)+struct.pack("<141d", *delta.tolist()))
    return original, row, dict(frames=len(y), boosted=int((y > 0).sum()),
                               suppressed=int((y < 0).sum()), row=sha256(row).hexdigest())


def outcome(label, old, new):
    result = Counter(files=1)
    for key, events in (("old", old), ("new", new)):
        result[key] = int([k for k, _ in events] == [label] if label else bool(events))
    result["added"] = int(result["new"] > result["old"])
    result["lost"] = int(result["new"] < result["old"])
    if label and result["old"] and result["new"]:
        delta = new[0][1] - old[0][1]
        result["earlier"] = int(delta < 0)
        result["later"] = int(delta > 0)
        result["saved_samples"] = -delta
    return result


def cases(root, corpus, bundle, positives=False):
    if bundle:
        if positives:
            field = clock.field
            rows = field.inputs(bundle / "audio", (bundle / "manifest.jsonl").read_text().splitlines())
            for key, (kind, label, path, _) in sorted(rows.items()):
                if kind != "development" or label not in (0, 1):
                    raise ValueError("Expected matched development rooms")
                if label:
                    buf = BytesIO()
                    field.stream(path, key, buf)
                    yield "room_positive", key, label, buf.getvalue()
            return
        for key, pcm, _ in forecast.rooms(bundle):
            yield "room", key, 0, pcm
        return
    seen = {p for _, _, _, p in corpus}
    for i, (k, p) in enumerate(clock.pending.development_clips(root)):
        group = "train" if p in seen else "other"
        for ms in (0, 10, 20):
            yield f"{group}/K{k}", (i, ms), k, bytes(ms*32)+p+bytes(16000)
    for i, p, _, target in clock.pending.cases(root):
        yield "pending", i, target[0], p


def scene_groups(root, subset, jobs, positives):
    # Re-render from known synthetic sources. Never infer voices from WAV names.
    sources, _ = room_pack.sources(root)
    seeds = room_pack.seeds(sources)
    selected = {"anchor": seeds[:2], "fresh": seeds[2:],
                "depth": room_pack.depth_seeds(seeds),
                "projection": room_pack.projection_seeds(seeds + room_pack.depth_seeds(seeds)),
                "transfer": room_pack.transfer_seeds(seeds),
                "constraints": room_pack.constraint_seeds(seeds),
                "guard": room_pack.guard_seeds(seeds)}[subset]
    groups = {}
    for seed in selected:
        for index, (voice, label, pcm) in sources.items():
            if bool(label) != positives:
                continue
            _, waves = room_pack.render((seed, label, pcm))
            if len(waves) != 12:
                raise ValueError("Expected six phases for each scene")
            for j, wave in enumerate(waves):
                key = sha256(wave).hexdigest()
                if key in groups:
                    raise ValueError("Duplicate scene PCM")
                scene = "room" if j < 6 else "room_motor"
                groups[key] = f"{voice}/{index}/{scene}"
    if len(jobs) != len(groups) or {job[1] for job in jobs} != groups.keys():
        raise ValueError("Room group and evaluation PCM differ")
    return groups


def continuous(root, exe, replay, original, row):
    clips = clock.pending.development_clips(root)
    out = {}
    for gap in (0, 300):
        targets, (pcm,) = clock.joined(clips, gap)
        base, prior = clock.audit.replay(replay, pack.PACK, pcm)
        group = {}
        for side, weights in (("old", original), ("new", row)):
            proc, events, _ = study(exe, pcm, weights)
            if side == "old" and (prior != events or base.stdout != proc.stdout or trace(base) != trace(proc)):
                raise ValueError("Stream control differs from R")
            words = [w for w, _ in events]
            ends = [end for _, end in events]
            hits, extra, overlap = clock.field.match_stream(targets, words, ends, len(pcm)//2)
            peaks = fit.s.soak.score(proc, len(pcm)//2, targets)
            clocks = {i: (end-targets[i][2]) for i, end in hits.items()}
            group[side] = dict(hits=clocks, extras=extra, overlap=overlap, peaks=peaks["matched"],
                               peak_misses=peaks["missed"], peak_extras=peaks["extras"])
        out[gap] = group
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "replay", "study"):
        parser.add_argument("--"+key, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rooms", type=Path)
    mode.add_argument("--streams", action="store_true", help="Compare the two gap settings in dual130")
    parser.add_argument("--guard", type=Path, help="Use separate development room negatives as anchors")
    parser.add_argument("--protect", action="store_true", help="Preserve WO scores on guard-room K1 positives")
    parser.add_argument("--by-scene", choices=("anchor", "fresh", "depth", "projection", "transfer", "constraints", "guard"),
                        help="Reproduce and verify the synthetic room inputs before stratifying")
    parser.add_argument("--positives", action="store_true", help="Score K1 instead of near negatives in rooms")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.positives or args.by_scene) and not args.rooms:
        parser.error("--positives and --by-scene require --rooms")
    if args.protect and not args.guard:
        parser.error("--protect requires --guard")

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in (args.replay, args.study)]

    initial = hashes()
    corpus = adapt.corpus(args.root)[0]
    jobs = [] if args.streams else list(cases(args.root, corpus, args.rooms, args.positives))
    guard = list(forecast.rooms(args.guard)) if args.guard else []
    if args.guard and not guard:
        parser.error("No guard negatives")
    protect = list(cases(args.root, corpus, args.guard, True)) if args.protect else []
    if args.protect and not protect:
        parser.error("No guard positives")
    if args.rooms and not jobs:
        parser.error("No matching room recordings")
    keys = {key for key, _, _ in guard}
    keys.update(job[1] for job in protect)
    if keys.intersection(sha256(job[-1]).hexdigest() for job in jobs):
        parser.error("Guard and evaluation overlap")
    groups = scene_groups(args.root, args.by_scene, jobs, args.positives) if args.by_scene else {}
    report = dict(binaries=initial, planned=2 if args.streams else len(jobs), dry_run=args.dry_run,
                  guard_files=len(guard), protected_files=len(protect),
                  guard_digest=clock.field.evidence_digest(sorted(keys)))
    if groups:
        report["by_scene"] = {name: Counter() for name in sorted(set(groups.values()))}
        report["scene_sha256"] = clock.field.evidence_digest(groups)
    if not args.dry_run:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        original, row, report["fit"] = train(torch, args.study, args.root, corpus, guard, protect)
        if args.streams:
            report["streams"] = continuous(args.root, args.study, args.replay, original, row)
        totals, changes = {}, []

        def check(job):
            group, key, label, pcm = job
            baseline, old = clock.audit.replay(args.replay, pack.PACK, pcm)
            control, same, active = study(args.study, pcm, original)
            if (old != same or baseline.stdout != control.stdout or trace(baseline) != trace(control)):
                raise ValueError("Original row does not reproduce R")
            _, new, _ = study(args.study, pcm, row)
            return group, key, label, old, new, active

        with ThreadPoolExecutor(3) as pool:
            for group, key, label, old, new, active in pool.map(check, jobs):
                counts = totals.setdefault(group, Counter())
                counts["active_frames"] += active
                if group == "pending":
                    counts["files"] += 1
                    counts["changed"] += old != new
                else:
                    result = outcome(label, old, new)
                    counts.update(result)
                    if groups:
                        report["by_scene"][groups[key]].update(result)
                if old != new:
                    changes.append([group, key[:12] if group.startswith("room") else key, old, new])
        report.update(totals=totals, changes=changes)
    if hashes() != initial:
        raise ValueError("Changed binary")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
