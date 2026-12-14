"""Offline XIAO/WO separability on clean-anchored K2 windows. No feature export."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_late_rows import MODELS
    from . import pcr02_r1_late_fit as fit, pcr02_r1_k2_rooms as rooms
else:
    from pcr02_r1_late_rows import MODELS
    import pcr02_r1_late_fit as fit
    import pcr02_r1_k2_rooms as rooms

a = fit.a
K2 = a.LABELS["小窝小窝"]


def anchors(tokens):
    peaks = [(i, k) for i, k in enumerate(tokens) if k and (not i or k != tokens[i-1])]
    if tuple(k for _, k in peaks) != K2:
        return None
    centers = [i for i, _ in peaks]
    if min(centers) < 2 or max(centers)+2 >= len(tokens):
        return None
    if any(b-a < 5 for a, b in zip(centers, centers[1:])):
        return None
    return centers


def extract(torch, head, probe, pcm):
    x, _ = a.features(torch, head, probe, a.padded(pcm))
    q, scales, bias, precise = head
    scores = (x[:, :-1] @ q.T) * scales + bias
    scores[:, list(a.KEEP)] = x[:, :-1] @ precise.T + bias[list(a.KEEP)]
    keep = scores[:, list(a.KEEP)]
    tokens = scores.argmax(1).tolist()
    scores[:, list(a.KEEP)] = -torch.inf
    return x, keep, [a.KEEP.index(k) if k in a.KEEP else 5 for k in tokens], scores.amax(1)


def blank_margin(gaps, leads, centers, j):
    """A WO onset may move up to five frames, strictly between adjacent XIAOs."""
    center = centers[j]
    low = max(center-5, centers[j-1]+1)
    high = min(center+6, centers[j+1] if j+1 < len(centers) else len(gaps))
    if min(gaps[center-2:center+3]) < 0:
        return "above"
    if min(gaps[low:high]) < 0:
        return "outside"
    if any(gaps[i] <= 2 and leads[i] > 4 for i in range(low, high)):
        return "near_clear"
    if min(gaps[low:high]) <= 2:
        return "near_competing"
    return "within4" if min(gaps[low:high]) <= 4 else "over4"


def competition(torch, data, centers, heads, counts, margins=None):
    x, keep, _, outside = data
    rival = torch.maximum(keep[:, 1:3].amax(1), outside)
    for name, (weight, bias) in heads.items():
        pair = x[:, :-1] @ weight.T + bias
        if name == "base" and margins is not None:
            gaps = (keep[:, 0] - pair[:, 1]).tolist()
            leads = (pair[:, 1] - torch.maximum(rival, pair[:, 0])).tolist()
            for j in (1, 3):
                margins[str(j)][blank_margin(gaps, leads, centers, j)] += 1
        for j, center in enumerate(centers):
            span = slice(center-2, center+3)
            target = pair[span, j % 2]
            active = target > keep[span, 0]
            best = active & (target > rival[span]) & (target > pair[span, 1-j%2])
            label = "xiao" if j % 2 == 0 else "wo"
            counts[name + "/" + label].update(total=1, above=int(active.any()), top=int(best.any()))


def windows(x, logits, centers):
    for j, center in enumerate(centers):
        # Pick the strongest of either syllable relative to blank without the target label.
        indices = range(center-2, center+3)
        i = max(indices, key=lambda t: float(max(logits[t, 3], logits[t, 4])-logits[t, 0]))
        yield j, x[i], float(logits[i, 3]-logits[i, 4]), float(
            max(logits[i, 3], logits[i, 4])-logits[i, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "probe"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    a.verified(args.probe, fit.fold.PROBE)
    model = a.verified(args.root / "r1-input-3656b28/model-int8.r1hq8", a.MODEL)
    packs = {name: a.verified(args.baseline if name == "base" else
                              args.variants / (name + ".r1hq8"), digest)
             for name, digest in MODELS.items()}
    train = fit.v.sources(args.root)[0]
    selected = rooms.select(a.load(args.root)[0], a.reviewed(args.root), train)
    training = [p for _, _, seq, p in train if seq == K2]
    evaluation = [p for _, label, p in selected.values() if label == 2]
    if (len(training), len(evaluation)) != (5, 16) or set(training).intersection(evaluation):
        raise ValueError("K2 source drift")
    report = dict(training=len(training), evaluation=len(evaluation), dry_run=args.dry_run)
    if args.dry_run:
        print(json.dumps(report))
        return
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    head = a.classifier(torch, bytearray(model))
    heads = {}
    for name, raw in packs.items():
        _, _, bias, precise = a.classifier(torch, bytearray(raw))
        heads[name] = precise[3:], bias[list(a.KEEP[3:])]
    counts = defaultdict(Counter)
    margins = defaultdict(Counter)
    def observations(clips, seeds, evaluate=False):
        for source, pcm in enumerate(clips):
            clean = extract(torch, head, args.probe, pcm)
            centers = anchors(clean[2])
            if centers is None:
                continue
            for seed in (None, *seeds):
                data = clean if seed is None else extract(torch, head, args.probe,
                        fit.v.render((pcm, seed, fit.v.FIXED)))
                if evaluate and seed is not None:
                    competition(torch, data, centers, heads, counts, margins)
                for row in windows(*data[:2], centers):
                    yield source, seed, row

    rows = list(observations(training, fit.ROOMS))
    if not rows:
        raise ValueError("No eligible training windows")
    design = torch.stack([x for _, _, (_, x, _, _) in rows])
    target = torch.tensor([1 if K2[j] == 3 else -1 for _, _, (j, *_rest) in rows],
                          dtype=design.dtype)
    gram = design.T @ design
    ridge = torch.eye(gram.size(0), dtype=gram.dtype) * gram.trace()/gram.size(0)
    weights = torch.linalg.solve(gram + ridge, design.T @ target)
    if not weights.isfinite().all():
        raise ValueError("Invalid linear probe")
    totals = defaultdict(Counter)
    used = set()
    for source, seed, (j, x, margin, strength) in observations(evaluation, range(922201, 922207), True):
        used.add(source)
        sign = 1 if K2[j] == 3 else -1
        base = sign * margin > 0
        probe = sign * float(x @ weights) > 0
        for part in ("all", str(j)):
            totals[("clean/" if seed is None else "far/") + part].update(
                total=1, base=int(base), probe=int(probe), gain=int(probe and not base),
                loss=int(base and not probe), below_blank=int(strength <= 0))
    if not used:
        raise ValueError("No eligible evaluation windows")
    a.verified(args.probe, fit.fold.PROBE)
    report.update(train_used=len({i for i, _, _ in rows}), eval_used=len(used), totals=totals,
                  competition=counts, wo_margins=margins)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
