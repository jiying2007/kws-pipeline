"""Compare host QDQ capacity and decoder effects on paired development signals."""
import argparse
import ctypes
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_r9_stress as stress


def variants(probes):
    import torch
    import torch.nn.functional as F
    for index, (name, label, raw) in enumerate(probes):
        if name.endswith("_tail_250"):
            continue
        x = torch.frombuffer(bytearray(raw), dtype=torch.int16).float()
        for rate in (90, 110):
            v = F.interpolate(x[None, None], size=round(len(x)*100/rate),
                              mode="linear", align_corners=False)[0, 0]
            yield "speed%d" % rate, label, v.round().short().numpy().tobytes()
        n = torch.randn(x.shape, generator=torch.Generator().manual_seed(41000+index))
        v = x + n * (x.norm() / (10**.75*n.norm()))
        yield "noise15", label, v.round().clamp(-32768, 32767).short().numpy().tobytes()


def summarize(rows):
    def hits(k):
        return sum(r["events"] == [k] for r in rows if r["label"] == k)
    return dict(hits=[hits(1), hits(2)],
                positives=[sum(r["label"] == k for r in rows) for k in (1, 2)],
                false_events=sum(len(r["events"]) for r in rows if r["label"] <= 0),
                negatives=sum(r["label"] <= 0 for r in rows))


def delta(base, rows):
    result = dict(lost=[], recovered=[], new_false=[], removed_false=[])
    for i, (a, b) in enumerate(zip(base, rows)):
        k = a["label"]
        x, y = a["events"], b["events"]
        if k > 0 and (x == [k]) != (y == [k]):
            result["lost" if x == [k] else "recovered"].append(i)
        if k <= 0 and x != y:
            for word in (1, 2):
                if x.count(word) != y.count(word):
                    result["new_false" if y.count(word) > x.count(word) else "removed_false"].append(i)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, action="append", default=[])
    p.add_argument("--decoder", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.dry_run and not args.output:
        p.error("need --output")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    probes = list(stress.evaluation.probes())
    samples = probes + list(stress.challenge())
    boundary = len(samples)
    samples.extend(variants(probes))
    ref = json.loads((stress.vote.R7/"base.json").read_bytes())
    lib = stress.vote.R7/"bridge.so"
    stress.pair.bound(lib, ref["bridge"])
    bridge = stress.evaluation.pair.Bridge(lib)
    alt = ctypes.CDLL(str(args.decoder.resolve())).r4_decode
    alt.argtypes = bridge.lib.r4_decode.argtypes
    features = [bridge.features(pcm) for _, _, pcm in samples]
    report = {"decoder_sha": stress.pair.sha(args.decoder.read_bytes()), "development": boundary,
              "samples": [(name, label, stress.pair.sha(pcm)) for name, label, pcm in samples],
              "arms": {}}
    for folder in [stress.vote.MODELS[0], *args.model]:
        q = folder/"dense"
        meta = json.loads((q/"ptq.json").read_bytes())
        pair = json.loads(stress.pair.bound(folder/"pair.json", meta["pair_sha256"]))
        digest = meta["arms"]["ctc"]["sha256"]
        graph = stress.pair.bound(q/"ctc.qdq.onnx", digest)
        if folder == stress.vote.MODELS[0] and digest != ref["model"]:
            raise ValueError("wrong base")
        if args.dry_run:
            print(folder.name, digest)
            continue
        runner = stress.npu_ptq.session(graph)
        rows = [[], []]
        for i, ((name, k, pcm), x) in enumerate(zip(samples, features)):
            scores = np.ascontiguousarray(stress.npu_ptq.replay(runner, x), dtype=np.float32)
            if scores.shape != (len(x), 5) or not np.isfinite(scores).all():
                raise ValueError("bad logits")
            for j, fn in enumerate([bridge.lib.r4_decode, alt]):
                ids = np.zeros(len(x), dtype=np.uint8)
                if fn(scores, len(x), ids):
                    raise ValueError("decoder failed")
                events = [[int(t), int(ids[t])] for t in np.flatnonzero(ids)]
                if not report["arms"] and not j and i < len(probes):
                    expected = ref["results"][i]
                    if expected["events"] != events or expected["pcm"] != stress.pair.sha(pcm):
                        raise ValueError("baseline drift")
                rows[j].append(dict(label=k, events=[w for _, w in events], frames=events))
        for j, arm in enumerate(rows):
            key = folder.name + ("_candidate" if j else "_original")
            if not report["arms"]:
                base = arm
            if key in report["arms"]:
                raise ValueError("duplicate arm")
            record = dict(model=digest, channels=pair["recipe"].get("channels", 64), rows=arm)
            for group, sl in [("dev", slice(None, boundary)), ("extra", slice(boundary, None))]:
                changes = delta(base[sl], arm[sl])
                record[group] = dict(summary=summarize(arm[sl]), delta=changes)
                print(key, group, record[group]["summary"], {k:len(v) for k,v in changes.items()}, flush=True)
            report["arms"][key] = record
    if not args.dry_run:
        with args.output.open("x") as f:
            json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
