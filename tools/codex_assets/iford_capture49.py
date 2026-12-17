"""Regenerate phase-specific primary QDQ, window and stream S02 traces."""
import argparse
import json
from pathlib import Path
import numpy as np

from tools.codex_assets import iford_eval41 as e, iford_incremental43 as inc
from tools.codex_assets.iford_replay48 import r, read, soft_path

BUILD = inc.ROOT / "build"


def capture(args):
    e.torch.set_num_threads(1)
    heads = BUILD / "iford-heads41/heads.json"
    frozen = read(r.BASE / f"s02{args.suite}.json")
    gate = read(BUILD / "iford-wide38/base.json")
    if (e.sha256(heads.read_bytes()).hexdigest() != frozen["heads"] or
            e.sha256(r.GRAPH.read_bytes()).hexdigest() != gate["graph"]):
        raise ValueError("wrong primary or heads")
    model = read(heads)
    net = e.npu_ptq.session(r.GRAPH.read_bytes())
    window = inc.Window(args.package, inc.LIB)
    verify = e.verifier(args.package, "s02", detailed=True)
    _, run = inc.runners(window, True, image=r.L5 / "L5/stream.img",
                         digest=inc.L5_DIGEST, soc_initialized=True)
    for name, source, slots, names in e.inputs(args.suite):
        original = frozen["results"][name]
        if e.sha256(source).hexdigest() != original["pcm"]:
            raise ValueError("PCM drift")
        for shift in args.shift:
            dest = args.root / f"{name}-{shift}.npz"
            if args.dry_run:
                continue
            if dest.exists():
                raise FileExistsError(dest)
            raw = bytes(shift * 1280) + source
            spans = [(lo+shift, hi+shift, k, ident) for lo, hi, k, ident in slots]
            w, ph, x = e.primary(net, raw)
            new = e.predict(model["primary"], x)
            busy = set()
            base = list(e.joint(w, ph, .40, gate, .35, True, busy))
            cache = {}

            def check(end):
                if end not in cache:
                    stop = (end+1)*1280
                    logits, ids, values = verify(raw[max(0, stop-77280):stop], 0)
                    hard = [float(values[-20:][ids[-20:] == k].max(initial=0)) for k in (1, 2)]
                    cache[end] = (hard, e.predict(model["secondary"], e.secondary(logits)).tolist())
                return cache[end]

            if shift == 0:
                cache.update({int(k): v for k, v in original["scores"].items()})
                with np.load(r.L5 / f"L5/s02-{name}.npz") as d:
                    if str(d["engine"]) != inc.L5_DIGEST or str(d["pcm"]) != original["pcm"]:
                        raise ValueError("wrong cached trace")
                    t, q, h = (d[k] for k in ("t", "q", "h"))
            else:
                t, q, h = map(np.asarray, zip(*inc.collect(window, run, raw)))
            print(name, shift, "stream", len(q), flush=True)
            prior = e.evaluate(raw, spans, names, base, new, check, True, True, busy,
                               scan_soft=(.75, .75), correction=.6)
            if not shift and prior["events"] != original["runs"]["gate42"]["events"]:
                raise ValueError("baseline drift")
            # Only score new windows on a proposed path, never use a future
            # score at the proposal time. Exclude unfinished end-of-stream windows.
            for i in np.flatnonzero(soft_path(q).max(1) >= .40):
                end = int(t[i]) + 6
                if end < len(raw)//1280 and not any(j in busy for j in range(end-6, end+1)):
                    check(end)
            info = dict(spans=spans, names=names, requests=prior["requests"], busy=sorted(busy),
                        events=prior["events"], pcm=e.sha256(raw).hexdigest(), scores=cache,
                        original=original["pcm"], engine=inc.L5_DIGEST)
            with dest.open("xb") as f:
                np.savez(f, w=w, t=t, q=q, h=h, info=json.dumps(info, allow_nan=False))
            print(name, shift, "done", len(cache), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--suite", choices=("mixed","speech","transfer","repeat","playback"), required=True)
    p.add_argument("--shift", type=int, choices=range(8), nargs="+", default=[0,2,4,6])
    p.add_argument("--dry-run", action="store_true")
    capture(p.parse_args())


if __name__ == "__main__":
    main()
