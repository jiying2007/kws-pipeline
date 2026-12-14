"""Prepare IFORD replay features or score a returned trace. No device access."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
RECORD = struct.Struct("<4Q10f")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(data, variant):
    import torch
    from frontend import features
    from tools.codex_assets import npu_pair, npu_iford, npu_stress
    torch.set_num_threads(1)
    groups, _ = npu_pair.corpus(data)
    rows = groups["development_a"] + groups["development_b"]
    samples = [(r[2], r[3]) for r in rows]
    samples.append((bytes(32000).join(pcm for pcm, label in samples if label == 0), -1))
    blocks, clips = [], []
    for i, (pcm, label) in enumerate(samples):
        wave = dict(npu_stress.variants(torch, pcm, 730+i))[variant]
        x = features(wave).numpy()
        clips.append(dict(pcm=sha(pcm), label=label, frames=len(x)))
        for j, (block, _) in enumerate(npu_iford.frames(x)):
            blocks.append(struct.pack("<I", int(j == 0)) + block.astype("<f4").tobytes())
    return clips, blocks


def encode(blocks):
    if not 0 < len(blocks) <= 4096 or any(len(b) != 260 for b in blocks):
        raise ValueError("invalid blocks")
    return struct.pack("<II", 0x3443574b, len(blocks)) + b"".join(blocks)


def simulate(model, blob):
    import calibrator_custom as sdk
    import numpy as np
    from tools.codex_assets.npu_iford import CONFIG
    sdk.set_soc_version("iford")
    if sdk.utils.get_sdk_version() != "S02":
        raise ValueError("unexpected SDK")
    sim = sdk.offline_simulator(str(model.resolve()), input_config=str(CONFIG), show_log=False)
    logits = []
    for reset, *values in struct.iter_unpack("<I64f", blob[8:]):
        if reset:
            history = np.zeros((1, 1, 254, 64), np.float32)
        sim.set_input(0, np.array(values, np.float32).reshape(1, 1, 2, 32))
        sim.set_input(1, history)
        sim.invoke()
        out, history = (sim.get_output(i).copy() for i in (0, 1))
        if (history.shape != (1, 1, 254, 64) or out.shape != (1, 1, 2, 5)
                or not np.isfinite(history).all() or not np.isfinite(out).all()):
            raise ValueError("invalid simulator output")
        logits.append(out.reshape(10))
    return np.stack(logits)


def score(raw, clips, offline, variant):
    import numpy as np
    count = sum((c["frames"]+1)//2 for c in clips)
    if not count or len(raw) != count*RECORD.size:
        raise ValueError("trace length")
    arr = np.array(list(RECORD.iter_unpack(raw)))
    if (not np.isfinite(arr).all() or (arr[:, 0] <= 0).any() or
            (np.diff(arr[:, :3], axis=1) < 0).any()):
        raise ValueError("invalid timings or logits")
    metrics = {}
    for i, name in enumerate(("invoke", "block", "scheduled_to_end", "cpu")):
        metrics[name] = np.percentile(arr[:, i]/1e6, [50, 95, 99, 100]).tolist()
    return dict(blocks=count, output=sha(raw), logits=sha(arr[:, 4:].astype("<f4").tobytes()),
                ms_p50_p95_p99_max=metrics,
                cpu_percent_period=float(arr[:, 3].mean()/400000),
                deadline_misses=int((arr[:, 2] > 40000000).sum()),
                **decode(arr[:, 4:].astype(np.float32), clips, offline, variant))


def decode(scores, clips, offline, variant):
    from tools.codex_assets import npu_events
    if len(clips) != len(offline) or len(scores) != sum((c["frames"]+1)//2 for c in clips):
        raise ValueError("clip count mismatch")
    pos, results = 0, []
    for clip, ref in zip(clips, offline):
        if any(ref[k] != v for k, v in clip.items()):
            raise ValueError("offline clip mismatch")
        n = clip["frames"]
        end = pos + (n+1)//2
        logits = scores[pos:end].reshape(-1, 5)[:n]
        hits = [list(h) for h in npu_events.events("ctc", logits)]
        results.append(dict(clip, events=hits))
        pos = end
    return dict(strict_hits=[sum(r["label"] == k and [e[1] for e in r["events"]] == [k]
                                 for r in results) for k in (1, 2)],
                negative_clips=sum(bool(r["events"]) for r in results if not r["label"]),
                negative_stream_events=sum(len(r["events"]) for r in results if r["label"] == -1),
                offline_changes=sum(r["events"] != ref["actual"] for r, ref in zip(results, offline))
                if variant == "original" else None, results=results)


def compare_trace(report, reference):
    """Compare like-for-like event traces, including the noisy continuous stream."""
    if reference.get("source") != "offline" or any(
            reference[k] != report[k] for k in ("variant", "input", "model", "blocks")):
        raise ValueError("simulator identity mismatch")
    actual, expected = report["results"], reference["results"]
    if len(actual) != len(expected) or any(
            a[k] != b[k] for a, b in zip(actual, expected) for k in ("pcm", "frames", "label")):
        raise ValueError("simulator stream mismatch")
    return dict(logits_equal=report["logits"] == reference["logits"],
                changed_streams=[i for i, (a, b) in enumerate(zip(actual, expected))
                                 if a["events"] != b["events"]])


def verify_capture(manifest, runner, model, features, raw):
    """Consume four ordered sha256sum lines captured in a single isolated run."""
    lines = manifest.decode("ascii").splitlines()
    expected = [("ctc_replay", sha(runner)), ("compact.img", model),
                ("input.bin", features), ("result.bin", sha(raw))]
    if len(lines) != len(expected):
        raise ValueError("capture file count")
    directory = None
    for line, (name, digest) in zip(lines, expected):
        parts = line.split()
        if len(parts) != 2 or parts[0] != digest or Path(parts[1]).name != name:
            raise ValueError("capture mismatch: " + name)
        parent = Path(parts[1]).parent
        if directory is not None and directory != parent:
            raise ValueError("mixed capture directories")
        directory = parent
    return dict(manifest=sha(manifest), runner=expected[0][1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--variant", choices=["original", "white_20dB"], default="original")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--smoke", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--trace", type=Path)
    mode.add_argument("--simulate", action="store_true")
    p.add_argument("--reference", type=Path, help="same-input simulator JSON for --trace")
    p.add_argument("--capture", type=Path, help="four device sha256sum lines for --trace")
    p.add_argument("--runner", type=Path, help="local copy of the replay executable")
    p.add_argument("--build", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if bool(args.capture) != bool(args.runner) or ((args.capture or args.reference) and not args.trace):
        p.error("use --capture with --runner, and --reference or --capture only with --trace")
    if (args.trace or args.simulate) and (not args.build or args.smoke or not (args.report or args.dry_run)):
        p.error("score needs --build and --report or --dry-run, no --smoke")
    sys.path[:0] = [str(ROOT), str(ROOT/"training")]
    clips, blocks = prepare(args.data, args.variant)
    blob = encode(blocks)
    report = dict(input=sha(blob), blocks=len(blocks), variant=args.variant,
                  tool=sha(Path(__file__).read_bytes()))
    if args.trace or args.simulate:
        ref = json.loads((args.build/"offline.json").read_bytes())
        model = sha((args.build/"compact.img").read_bytes())
        if args.input.read_bytes() != blob or model != ref["model"] or ref["phase"] != "offline":
            raise ValueError("input or model mismatch")
        report["model"] = model
        if args.simulate:
            scores = simulate(args.build/"compact.img", blob)
            report.update(source="offline", logits=sha(scores.tobytes()),
                          **decode(scores, clips, ref["results"], args.variant))
        else:
            raw = args.trace.read_bytes()
            report["capture"] = None
            if args.capture:
                report["capture"] = verify_capture(args.capture.read_bytes(), args.runner.read_bytes(),
                                                   model, report["input"], raw)
            report.update(source="trace", **score(raw, clips, ref["results"], args.variant))
            if args.reference:
                reference = args.reference.read_bytes()
                report["comparison"] = dict(reference=sha(reference),
                                          **compare_trace(report, json.loads(reference)))
    elif not args.dry_run:
        with args.input.open("xb") as f:
            f.write(blob)
        if args.smoke:
            with args.smoke.open("xb") as f:
                f.write(encode(blocks[:4]))
    if args.report and not args.dry_run:
        with args.report.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print({k:v for k,v in report.items() if k != "results"})


if __name__ == "__main__":
    main()
