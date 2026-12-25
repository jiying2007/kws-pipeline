"""Replay agreement between a recent primary pair and a rejected window."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from tools.codex_assets.iford_heads41 import primary
from tools.codex_assets.iford_joint37 import bench, inputs, npu_ptq
from tools.codex_assets.iford_fusion43 import scores
from tools.codex_assets.iford_incremental43 import L5_DIGEST


def support(words, requests, cache):
    pairs = np.minimum(words[:-1, 1:], words[1:, 1:])
    for block in requests:
        end = 2*block+1
        pair = pairs[max(0, end-32):end].max(0)
        hard, soft = cache[str(block)]
        k = int(np.argmax(soft))
        if not max(hard) and k == int(pair.argmax()):
            yield block, k+1, float(pair[k]), soft[k]


def aligned(words, times, seq):
    pairs = np.minimum(words[:-1, 1:], words[1:, 1:])
    for block, path in zip(times, seq):
        end = int(2*block+1)
        peak = pairs[max(0, end-32):end].max(0)
        k = int(path.argmax())
        if k == int(peak.argmax()):
            yield int(block), k+1, float(peak[k]), float(path[k])


def corroborated(paths, windows, horizon=15):
    """Only emit after both sources agree. A new event expires after 600 ms."""
    history = {}
    for t, source, pair, score in sorted(
            (t, side, pair, score) for side, rows in enumerate((paths, windows))
            for t, k, pair, score in rows if k == 2):
        history[source] = (t, pair, score)
        if len(history) == 2 and t - history[1-source][0] <= horizon:
            a, b = history[0], history[1]
            yield t, 2, min(a[1], b[1]), a[2], b[2]


def combine(base, stream, rescue):
    last = [-100]*3
    result, added = [], set()
    for t in sorted(set(base) | set(stream) | set(rescue)):
        k = base.get(t) or stream.get(t) or rescue[t]
        if t-last[k] < 30 and (t not in base or last[k] in added):
            continue
        last[k] = t
        if t not in base:
            added.add(t)
        result.append([t, k])
    return result


def plain(value):
    """Convert numpy scalars and nested sequences into JSON-safe values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def event_sources(base, stream, candidate):
    """Record the first source that wins each combined event."""
    origins = {}
    for t in base:
        origins[int(t)] = "gate42"
    for t in stream:
        origins.setdefault(int(t), "stream")
    for t in candidate:
        origins.setdefault(int(t), "candidate")
    return origins


def annotate_events(events, origins, stream_scores, candidate_scores, base_scores=None):
    """Attach confidence and source to combined events for the new harness."""
    base_scores = {} if base_scores is None else base_scores
    rows = []
    for t, k in events:
        t, k = int(t), int(k)
        source = origins.get(t, "unknown")
        if source == "stream":
            confidence = float(stream_scores.get(t, 1.0))
        elif source == "candidate":
            confidence = float(candidate_scores.get(t, 1.0))
        elif source == "gate42":
            confidence = float(base_scores.get(t, 1.0))
        else:
            confidence = 1.0
        confidence = min(max(confidence, 0.0), 1.0)
        rows.append([t, k, confidence, source])
    return rows


def load_suite(suite):
    return list(inputs(suite))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "model", "traces"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--l5", action="store_true")
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--repeat-check", action="store_true",
                   help="compare extra repeat-word proposals against frozen Gate44")
    p.add_argument("--triple", action="store_true")
    p.add_argument("--independent", action="store_true",
                   help="ablate the primary veto on strong streaming paths after Gate44B")
    p.add_argument("--stream-only", action="store_true",
                   help="ablate Gate42 outputs and window verification, retain primary pair features")
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--events-output", type=Path,
                   help="write per-event Gate44B replay for one threshold pair")
    p.add_argument("--events-lo", type=float, default=0.25,
                   help="pair threshold for --events-output (default: 0.25)")
    p.add_argument("--events-hi", type=float, default=1.0,
                   help="path threshold for --events-output (default: 1.00)")
    a = p.parse_args()
    if a.stream_only and (not a.aligned or a.triple or a.repeat_check):
        p.error("--stream-only requires --aligned alone")
    if a.triple and (not a.repeat_check or a.aligned):
        p.error("--triple requires --repeat-check without --aligned")
    if a.independent and not a.triple:
        p.error("--independent requires --triple")
    allowed_lo = (.25,) if a.independent else (.15,.20,.25,.30,.35,.40,.45,.50,.55)
    allowed_hi = (.10,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,1.)
    if not any(abs(a.events_lo - value) < 1e-9 for value in allowed_lo):
        p.error(f"--events-lo must be one of {allowed_lo}")
    if not any(abs(a.events_hi - value) < 1e-9 for value in allowed_hi):
        p.error(f"--events-hi must be one of {allowed_hi}")
    torch.set_num_threads(1)
    net = npu_ptq.session(a.model.read_bytes())
    head = json.loads((a.root/"classifier.json").read_text())["model"]
    data = {}
    event_data = {}
    events_key = f"{a.events_lo:.2f}-{a.events_hi:.2f}"
    for suite in ("repeat", "speech", "transfer", "playback", "mixed"):
        ref = json.loads((a.root/f"s02{suite}.json").read_text())["results"]
        # eSpeak NG must not be initialized twice in the same process.
        if suite in ("speech", "transfer"):
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as worker:
                batch = worker.submit(load_suite, suite).result(timeout=90)
        else:
            batch = inputs(suite)
        for name, raw, spans, names in batch:
            d = np.load(a.traces/f"s02-{name}.npz")
            src = ref[name]
            if sha256(raw).hexdigest() != src["pcm"] or str(d["pcm"]) != src["pcm"]:
                raise ValueError("PCM drift")
            if a.l5 and str(d["engine"]) != L5_DIGEST:
                raise ValueError("wrong image")
            run = src["runs"]["gate42"]
            seq, word = scores(d["q"], d["h"], head)
            stream = {}
            stream_scores = {}
            for t, row in zip(d["t"], np.sqrt(seq*word)):
                k = int(row.argmax())
                if row[k] >= (.60, .70)[k]:
                    stream[int(t)] = k+1
                    stream_scores[int(t)] = float(row[k])
            words = primary(net, raw)[0]
            aligned_rows = list(aligned(words, d["t"], seq))
            rows = aligned_rows if a.aligned else list(support(words, run["requests"], src["scores"]))
            selected = {}
            selected_scores = {}
            if a.repeat_check:
                repeat_rows = list(aligned(words, d["t"], seq))
                selected = {int(t):int(k) for t,k,x,y in repeat_rows if x>=.25 and y>=.55}
                selected_scores = {int(t):min(float(x), float(y))
                                   for t,k,x,y in repeat_rows if x>=.25 and y>=.55}
            if a.triple:
                rows = [(t,k,x,y) for t,k,x,y,z in corroborated(aligned_rows,rows)
                        if z>=.5]
            if a.independent:
                extra = {int(t):int(k) for t,k,x,y in rows if x>=.45 and y>=.30}
                extra_scores = {int(t):min(float(x), float(y))
                                for t,k,x,y in rows if x>=.45 and y>=.30}
                extra.update(selected)
                extra_scores.update(selected_scores)
                selected = extra
                selected_scores = extra_scores
                rows = [(int(t), int(path.argmax())+1, 1., float(path.max()))
                        for t,path in zip(d["t"], seq)]
            base_events = {} if a.stream_only else dict(run["events"])
            base_scores = {}
            score_cache = src.get("scores", {})
            for t, k in base_events.items():
                row = score_cache.get(str(int(t)))
                if (isinstance(row, (list, tuple)) and len(row) > 1
                        and isinstance(row[1], (list, tuple, np.ndarray))):
                    soft = row[1]
                    index = int(k) - 1
                    if 0 <= index < len(soft):
                        base_scores[int(t)] = float(soft[index])
            for lo in allowed_lo:
                for hi in allowed_hi:
                    candidate = {}
                    candidate_scores = {}
                    for t,k,x,y in rows:
                        if x>=lo and y>=hi and (a.independent or not a.repeat_check or k==2):
                            candidate[int(t)] = int(k)
                            candidate_scores[int(t)] = min(float(x), float(y))
                    for t,k in selected.items():
                        candidate[t] = k
                        candidate_scores.setdefault(t, selected_scores.get(t, 1.0))
                    e = combine(base_events, stream, candidate)
                    r = bench.summary(e, spans, names)
                    key = f"{lo:.2f}-{hi:.2f}"
                    data.setdefault(key, {})[name] = [
                        *r["hits"], r["false_events"], r["wrong_multiple"], r["near"], r["conversation"]]
                    if key == events_key:
                        origins = event_sources(base_events, stream, candidate)
                        event_data.setdefault(name, {
                            "spans": plain(spans),
                            "events": annotate_events(
                                e, origins, stream_scores, candidate_scores, base_scores),
                        })
            print(name, data["0.25-1.00"][name], data["0.25-0.55"][name], flush=True)
    if not a.dry_run:
        if not a.output:
            p.error("need --output")
        with a.output.open("x") as f:
            json.dump(data, f, allow_nan=False)
    if a.events_output is not None:
        if not event_data:
            p.error(f"no replay events produced for {events_key}")
        payload = {
            "schema": "kws-iford-gate44b-events-v1",
            "configuration": {
                "lo": a.events_lo,
                "hi": a.events_hi,
                "aligned": a.aligned,
                "repeat_check": a.repeat_check,
                "triple": a.triple,
                "independent": a.independent,
                "stream_only": a.stream_only,
                "l5": a.l5,
            },
            "suites": event_data,
        }
        with a.events_output.open("x") as f:
            json.dump(payload, f, allow_nan=False)


if __name__ == "__main__":
    main()
