"""Compare single-phase and multi-phase CTC fitting without writing weights."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import sys

if __package__:
    from .pcr02_r1_fold import a, voice, PROBE, RESIDUAL
else:
    from pcr02_r1_fold import a, voice, PROBE, RESIDUAL


def jobs(train, test):
    fit, _ = voice.schedule(train, test, 0)
    return {k: v for k, v in fit.items() if k[1] == "varied"}


def fitting(torch, model, probe, train, views, groups):
    head = a.classifier(torch, bytearray(model))
    raw, shifted = {}, {}
    for i, _, seq, pcm in train:
        def extract(p):
            return (*a.features(torch, head, probe, p), seq)
        raw[i] = extract(pcm)
        for n, clip in enumerate((pcm, views[i,"varied",0], views[i,"varied",1])):
            for ms in (0, 10, 20):
                shifted[i,n,ms] = extract(a.padded(clip, ms))
    weights, stats = {}, {}
    for fold, ids in enumerate(sorted(set(groups.values()))):
        anchors = [raw[i] for i in ids]
        for method, phases in (("single", (0,)), ("shift", (0, 10, 20))):
            samples = []
            for ms in phases:
                samples.extend(anchors)
                samples.extend(shifted[i,0,ms] for i in ids)
                samples.extend(shifted[i,n,ms] for i in ids for n in (1, 2))
            weights[ids,method], stats[f"{fold}/{method}"] = a.fit(torch, samples, anchors)
            if len(ids) == len(train) and method == "single" and stats[f"{fold}/{method}"]["sha256"] != RESIDUAL:
                raise ValueError("Full-fit baseline drift")
    return weights, stats


def evaluate(probe, weights, cases):
    def check(case):
        name, index, ids, label, clip, ms = case
        pcm = clip if name == "raw64" else a.padded(clip, ms)
        old, new = (a.run(probe, pcm, "--adapt", weights[ids,m])[0] for m in ("single","shift"))
        return name, index, label, a.compare(label, old, new)
    totals, detail = defaultdict(Counter), defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, index, label, result in pool.map(check, cases):
            totals[f"{name}/{label}"].update(result)
            if name == "far" and label:
                detail[index].update(result)
    return dict(totals=totals, far=detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=["full", "folds", "controls"], default="full")
    args = parser.parse_args()
    if sys.byteorder != "little":
        raise ValueError("Little-endian host required")
    a.verified(args.probe, PROBE)
    model = a.verified(args.root / "r1-input-3656b28/model-int8.r1hq8", a.MODEL)
    train, test, groups = voice.sources(args.root)
    fit = jobs(train, test)
    ids = tuple(i for i, *_ in train)
    if args.mode != "folds":
        groups = dict.fromkeys(groups, ids)
    clean, scenes = a.load(args.root)
    if args.mode == "controls":
        cases = [(name, i, ids, w, p, ms)
                 for i, (name, w, p) in enumerate(voice.full_controls(args.root, train))
                 for ms in range(1 if name == "raw64" else 30)]
    else:
        cases = [(name, i, groups[v], w, clip, ms)
                 for i, (key, (v, w, p)) in enumerate(zip(clean, test))
                 for name, clip in (("clean", p), ("far", scenes["far_motor"][key]))
                 for ms in (range(30) if name == "far" else (0, 10, 20))]
    report = dict(mode=args.mode, cases=len(cases), renders=len(fit), dry_run=args.dry_run)
    if not args.dry_run:
        with ProcessPoolExecutor(max_workers=4) as pool:
            views = dict(zip(fit, pool.map(voice.render, fit.values())))
        if set(views.values()) & {case[4] for case in cases}:
            raise ValueError("Training view overlap")
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        weights, stats = fitting(torch, model, args.probe, train, views, groups)
        report.update(fit=stats, torch=torch.__version__, **evaluate(args.probe, weights, cases))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
