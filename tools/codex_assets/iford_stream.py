"""Offline FP32 causal R1 replay, with a rolling full-window parity oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import iford_cascade as cascade, iford_fsmn as model, npu_ptq


def features(window, pcm):
    """One preceding context row supplies the two left fbank frames at a join."""
    import numpy as np
    rows = []
    start = 0
    while len(pcm)-start >= 1440:
        part = pcm[start:start+2*model.SAMPLES]
        x, n = window.features(part)
        rows.append(x[0, 0, int(start != 0):n])
        if start+len(part) == len(pcm):
            break
        start += (model.FRAMES-1)*960
    result = np.concatenate(rows)
    if len(result) != 1+(len(pcm)-1440)//960:
        raise ValueError("bad feature alignment")
    return result


def replay(runner, reference, x, chunk):
    import numpy as np
    states = [np.zeros((1, 128, 1, 11), np.float32) for _ in range(4)]
    logits, error = [], 0.
    def pack(rows, size):
        return np.pad(rows.T, ((0, 0), (0, size-len(rows))))[None, :, None, :]
    for start in range(0, len(x), chunk):
        end = min(len(x), start+chunk)
        feed = {f"state{i}": value for i, value in enumerate(states)}
        out, *states = runner.run(None, dict(feed, features=pack(x[start:end], chunk)))
        if len(states) != 4 or not all(np.isfinite(s).all() for s in states):
            raise ValueError("invalid cache")
        row = out[0, :, 0, :end-start].T
        # Four causal filters of width 12 require exactly 44 preceding rows.
        left = max(0, start-44)
        baseline = reference.run(None, {"features": pack(x[left:end], 80)})[0]
        expected = baseline[0, :, 0, start-left:end-left].T
        if not np.isfinite(row).all() or not np.allclose(row, expected, atol=.001, rtol=1e-5):
            raise ValueError("streaming logits drift")
        error = max(error, float(np.abs(row-expected).max()))
        logits.append(row)
    return np.concatenate(logits), error


def decode(window, logits, chunk):
    import numpy as np
    ptr = np.ctypeslib.ndpointer
    fn = window.lib.window_scored
    fn.argtypes = [ptr(np.float32, flags="C_CONTIGUOUS"), cascade.c.c_size_t,
                   ptr(np.uint8), ptr(np.float32)]
    events, cooldown = [], [0, 0, 0]
    for start in range(0, len(logits), chunk):
        end = min(len(logits), start+chunk)
        left = max(0, end-80)
        data = np.ascontiguousarray(logits[left:end])
        ids = np.zeros(len(data), np.uint8)
        scores = np.zeros(len(data), np.float32)
        if fn(data, len(data), ids, scores):
            raise ValueError("decode failed")
        for i in np.flatnonzero(ids):
            k, frame = int(ids[i]), left+int(i)
            if frame >= max(start, cooldown[k]) and scores[i] >= (.6 if k == 1 else .5):
                events.append(k)
                cooldown[k] = frame+34
    return events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--chunk", type=int, choices=(1, 4, 10, 20), default=10)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.output and not args.dry_run:
        p.error("need --output")
    w = cascade.verify.Window(args.package, args.lib)
    graph = model.export(w.raw, chunk=args.chunk)
    runner = npu_ptq.session(graph)
    reference = npu_ptq.session(model.export(w.raw))
    if args.dry_run:
        print("verified streaming graph and R1 weights")
        return
    import torch
    torch.set_num_threads(1)
    probes = list(cascade.stress.evaluation.probes())
    suites = {"repeat": cascade.repeat_probes(probes), "speech": cascade.speech_probes(),
              "mixed": cascade.mixed_probes(probes),
              "all": probes+list(cascade.stress.challenge())+list(cascade.variants(probes))}
    report = dict(chunk=args.chunk, graph=hashlib.sha256(graph).hexdigest(), device=False,
                  backend="host-fp32", cache_bytes=4*128*11*4, suites={})
    for suite, samples in suites.items():
        rows = []
        for name, label, pcm in samples:
            x = features(w, pcm+bytes(23040+(-len(pcm))%1280))
            y, error = replay(runner, reference, x, args.chunk)
            rows.append(dict(name=name, label=label, pcm=hashlib.sha256(pcm).hexdigest(),
                             frames=len(y), max_error=error, events=decode(w, y, args.chunk)))
        report["suites"][suite] = dict(metrics=cascade.summarize(rows), rows=rows)
        print(suite, cascade.summarize(rows), flush=True)
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
