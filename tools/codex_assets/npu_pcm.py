"""R5 PCM preparation and paired trace checks. No device access."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def corpus(root):
    import torch
    from tools.codex_assets import npu_pair, npu_stress
    groups, _ = npu_pair.corpus(root)
    samples = [(r[2], r[3]) for r in groups["development_a"] + groups["development_b"]]
    samples.append((bytes(32000).join(p for p, k in samples if not k), -1))
    for variant in ("full", "noise"):
        for i, (pcm, label) in enumerate(samples):
            if variant == "noise":
                x = dict(npu_stress.variants(torch, pcm, 730+i))["white_20dB"]
                pcm = (x*32768).round().clamp(-32768, 32767).to(torch.int16).numpy().tobytes()
            yield variant, label, pcm


def encode(samples):
    return struct.pack("<II", 0x354d4350, len(samples)) + b"".join(
        struct.pack("<I", len(p)//2) + p for _, _, p in samples)


def schedule(samples):
    for i, (_, _, pcm) in enumerate(samples):
        n = len(pcm)//2
        end = 0
        while end < n:
            end = min(n, end + (640 if end else 720))
            yield i, end


def read_trace(path, samples, ipu):
    import numpy as np
    rows = path.read_text().splitlines()
    if not rows or not rows[0].startswith("T "):
        raise ValueError("missing epoch")
    epoch = int(rows[0][2:])
    blocks, decoded, early = [], [], []
    plan = list(schedule(samples))
    hits = [[] for _ in samples]
    for row in rows[1:]:
        tag, *fields = row.split()
        values = list(map(int, fields))
        if tag == "E":
            i, word, end = values
            if (len(blocks) >= len(plan) or plan[len(blocks)][0] != i
                    or word not in (1, 2) or not 0 < end <= plan[len(blocks)][1]):
                raise ValueError("invalid event")
            if ipu and (end < 400 or (end-400) % 320):
                raise ValueError("unaligned frame")
            hits[i].append([word, end])
        elif tag == "B":
            if len(values) != 6 or min(values) < 0 or not values[2] <= values[3] <= values[4]:
                raise ValueError("bad timing")
            blocks.append(values)
        elif tag == "D" and ipu:
            decoded.append(values)
        elif tag == "A" and ipu and len(values) == 4 and min(values) >= 0:
            early.append(values)
        else:
            raise ValueError("invalid trace")
    if [tuple(b[:2]) for b in blocks] != plan:
        raise ValueError("PCM gap or duplicate")
    if early and [tuple(b[:2]) for b in early] != plan:
        raise ValueError("missing early computation")
    expected = []
    for i, end, invoke, *_ in blocks:
        frames = max(0, 1+(end-400)//320)
        previous = expected[-1][1] if expected and expected[-1][0] == i else 0
        if bool(invoke) != (ipu and frames > previous):
            raise ValueError("unexpected invocation")
        if invoke:
            expected.append([i, frames])
    if decoded != expected:
        raise ValueError("invalid tail or state")
    timing = np.array(blocks)[:, 2:]
    if early:
        timing[:, 3] += np.array(early)[:, 3]
    return dict(epoch=epoch, events=hits, trace=sha(path.read_bytes()), chunks=len(blocks),
                early_ms_p99=float(np.percentile(np.array(early)[:, 2], 99)/1e6) if early else None,
                late_chunks=[[i, end] for i, end, _, _, elapsed, _ in blocks if elapsed > 40000000],
                invokes=len(decoded), misses=int((timing[:, 2] > 40000000).sum()),
                cpu_pct=float(timing[:, 3].sum()*100/(62500*sum(len(p)//2 for _, _, p in samples))),
                ms_p50_p95_p99_max=np.percentile(timing/1e6, [50, 95, 99, 100], axis=0).T.tolist())


def compare(samples, a, b):
    if a["epoch"] and b["epoch"] and a["epoch"] != b["epoch"]:
        raise ValueError("epoch mismatch")
    out = {}
    for variant in ("full", "noise"):
        m = {}
        for name, trace in (("ipu", a), ("r1", b)):
            pairs = [(label, events) for (v, label, _), events in zip(samples, trace["events"]) if v == variant]
            m[name] = dict(strict=[sum(label == k and [e[0] for e in events] == [k]
                                       for label, events in pairs) for k in (1, 2)],
                           negative_events=sum(len(events) for label, events in pairs if label == 0),
                           continuous=sum(len(events) for label, events in pairs if label < 0))
        out[variant] = m
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--dir", required=True, type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--r1", type=Path)
    p.add_argument("--host-paced", type=Path, help="separate host clock, align by sample index")
    p.add_argument("--ipu", type=Path)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if (args.r1 and args.host_paced) or ((args.r1 or args.host_paced) and not args.ipu):
        p.error("select one R1 trace with --ipu")
    sys.path[:0] = [str(ROOT), str(ROOT/"training")]
    import torch
    import numpy as np
    from frontend import features
    from tools.codex_assets import npu_iford
    torch.set_num_threads(1)
    samples = list(corpus(args.data))
    blob = encode(samples)
    folder = args.dir.resolve()
    source = folder/"pair.pcm5"
    manifest = dict(input=sha(blob), tool=sha(Path(__file__).read_bytes()),
                    samples=[dict(variant=v, label=k, sha=sha(p), length=len(p)//2) for v, k, p in samples])
    if args.prepare:
        if not args.dry_run:
            with source.open("xb") as f:
                f.write(blob)
            with (folder/"smoke.pcm5").open("xb") as f:
                f.write(encode([("full", 1, samples[0][2][:5280])]))
            for exe, dest in (("features", "fe.bin"), ("host_r1", "host.trace")):
                subprocess.run([folder/exe, "-", source, folder/dest, "0", "0"], check=True)
    if not args.prepare or not args.dry_run:
        if source.read_bytes() != blob:
            raise ValueError("PCM identity")
        baseline = np.stack([x for _, _, raw in samples for x, _ in npu_iford.frames(
            features(torch.frombuffer(bytearray(raw), dtype=torch.int16).float()/32768).numpy())])
        actual = np.fromfile(folder/"fe.bin", "<f4").reshape(baseline.shape)
        error = np.abs(actual-baseline)
        manifest.update(max_feature_error=float(error.max()), feature_blocks=len(actual))
        if not np.isfinite(error).all() or error.max() > .001:
            raise ValueError("frontend drift " + str(error.max()))
        host = read_trace(folder/"host.trace", samples, False)
        manifest["host_r1"] = host
        if args.ipu:
            a = read_trace(args.ipu, samples, True)
            b = read_trace(args.r1, samples, False) if args.r1 else host
            if not a["epoch"] or (args.r1 and not b["epoch"]) or b["events"] != host["events"]:
                raise ValueError("R1 reference or clock mismatch")
            metrics = compare(samples, a, b)
            if args.host_paced:
                b = read_trace(args.host_paced, samples, False)
                if not b["epoch"] or b["events"] != host["events"]:
                    raise ValueError("paced R1 mismatch")
            manifest.update(ipu=a, r1=b, same_clock=bool(args.r1), results=metrics)
            changes = []
            for i, ((variant, _, _), events) in enumerate(zip(samples, a["events"])):
                ref = json.loads((ROOT/f"build/npu-r4-board/sim-1212-{variant}.json").read_bytes())
                expected = [[k, 400+320*t] for t, k in ref["results"][i % 13]["events"]]
                if expected != events:
                    changes.append(dict(index=i, reference=expected, actual=events))
            manifest["r4_event_differences"] = changes
    if args.report and not args.dry_run:
        with args.report.open("x") as f:
            json.dump(manifest, f, indent=2, allow_nan=False)
    print({k:v for k,v in manifest.items() if k not in ("samples", "host_r1", "ipu", "r1")})


if __name__ == "__main__":
    main()
