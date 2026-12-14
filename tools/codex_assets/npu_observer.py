"""Build R6 synthetic probes and check the independent IFORD timeline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_pcm, pcr02_r4_pair


def scenes():
    import numpy as np
    _, cases = pcr02_r4_pair.prepare(ROOT / "build")
    for scene in ("original", "reflection", "far_motor", "rear_playback", "mid_media_v2"):
        source = "original" if scene == "reflection" else scene
        rows = [(k, pcm) for name, role, k, pcm in cases
                if role == "development" and name == source]
        if Counter(k for k, _ in rows) != {1: 2, 2: 2, 0: 4}:
            raise ValueError("unexpected development split")
        for k, pcm in rows:
            if scene == "reflection":
                x = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
                y = x * 10
                for delay, gain in [(480, 5), (960, 3), (1920, 2)]:
                    y[delay:] += gain * x[:-delay]
                pcm = np.rint(y / 20).astype("<i2").tobytes()
            yield scene, k, pcm


def timeline(path, samples):
    import numpy as np
    records = path.read_text().splitlines()
    if not records or any(not row.strip() for row in records) or not records[-1].startswith("S "):
        raise ValueError("incomplete replay")
    rows = iter(records)
    tag, epoch = next(rows).split()
    if tag != "T" or int(epoch) <= 0:
        raise ValueError("missing clock")
    events = [[] for _ in samples]
    times, depth, paired = [], [], []
    split = []
    plan = set(npu_pcm.schedule(samples))
    for i, (_, _, pcm) in enumerate(samples):
        pos = frames = 0
        length = len(pcm)//2
        while pos < length:
            pos = min(length, pos + (320 if pos else 400))
            count = max(0, 1+(pos-400)//320)
            if pos < length:
                count -= count % 2
            row = next(rows).split()
            previous = frames
            while row[0] == "E":
                stream, word, end = map(int, row[1:])
                index, remainder = divmod(end-400, 320)
                if (stream != i or word not in (1, 2) or remainder or
                        not previous <= index < count):
                    raise ValueError("stale or invalid event")
                events[i].append([word, end])
                previous = index+1
                row = next(rows).split()
            if row[0] == "Q7" and len(row) != 9:
                raise ValueError("incomplete Q7 packet")
            offered = int(row.pop()) if row[0] == "Q7" else None
            stream, offset, peak, decoded, lag, elapsed, ipu = map(int, row[1:])
            if offered is not None:
                if not 0 <= offered <= lag:
                    raise ValueError("invalid producer time")
                split.append((offered, lag-offered))
            if (row[0] not in ("Q", "Q7") or (stream, offset, decoded) != (i, pos, count)
                    or not 1 <= peak <= 4 or not 0 <= lag <= elapsed <= 160000000
                    or not 0 <= ipu <= elapsed-lag or bool(ipu) != (frames < count)):
                raise ValueError("invalid queue or decode timeline")
            frames = count
            times.append((lag, elapsed, ipu))
            depth.append(peak)
            if (i, pos) in plan:
                paired.append(elapsed)
    tag, send, cpu = next(rows).split()
    if (tag != "S" or list(rows) or len(paired) != len(plan) or min(int(cpu), int(send)) <= 0
            or len(split) not in (0, len(times))):
        raise ValueError("incomplete replay")
    def percentiles(x):
        return np.percentile(np.array(x)/1e6, [50, 95, 99, 100], axis=0).T.tolist()
    return dict(epoch=int(epoch), events=events, trace=npu_pcm.sha(path.read_bytes()),
                producer_handoff_ms=percentiles(split) if split else None,
                packets=len(times), peak=max(depth), blocks=len(paired),
                wait_finish_ipu_ms=percentiles(times), pair_ms=percentiles(paired),
                misses=sum(t > 40000000 for t in paired), send_max_ms=int(send)/1e6,
                cpu_pct=int(cpu)*100/(62500*sum(len(p)//2 for _, _, p in samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT/"build/npu-r6-observer")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pair", action="store_true")
    group.add_argument("--second", action="store_true", help="check the R4 2026 scene trace")
    group.add_argument("--guard", action="store_true", help="check guarded R5 pair repeat")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.second or args.guard) and not args.check:
        parser.error("--second and --guard require --check")
    paired = args.pair or args.guard
    name = "pair" if paired else "scene"
    run = "guard" if args.guard else "second" if args.second else name
    samples = list(npu_pcm.corpus(ROOT/"build/data-publish/kws-data-20260930")
                   if paired else scenes())
    raw = npu_pcm.encode(samples)
    report = dict(streams=len(samples), seconds=sum(len(p) for _, _, p in samples)/32000,
                  sha256=npu_pcm.sha(raw))
    target = args.dir/(name+".pcm5")
    if args.check:
        base = ROOT/"build/npu-r5-pcm"
        if target.read_bytes() != raw:
            raise ValueError("input changed")
        ipu = timeline(args.dir/(run+".trace"), samples)
        r1_name = run if paired else name
        r1 = npu_pcm.read_trace(args.dir/(r1_name+"-r1.trace"), samples, False)
        if paired:
            if (ipu["epoch"] != r1["epoch"] or
                    ipu["events"] != npu_pcm.read_trace(base/"repeat.trace", samples, True)["events"]
                    or r1["events"] != npu_pcm.read_trace(base/"host.trace", samples, False)["events"]):
                raise ValueError("R5 event or paired clock mismatch")
        report.update(ipu=ipu, r1=r1, scores={})
        for variant in dict.fromkeys(x[0] for x in samples):
            scores = {}
            for key, data in (("ipu", ipu), ("r1", r1)):
                rows = [(k, [v for v, _ in hits]) for (vname, k, _), hits in zip(samples, data["events"])
                        if variant == vname]
                scores[key] = [sum(k == word and ids == [word] for k, ids in rows)
                               for word in (1, 2)] + [sum(len(ids) for k, ids in rows if k <= 0)]
            report["scores"][variant] = scores
        if not args.dry_run:
            with (args.dir/(run+".json")).open("x") as out:
                json.dump(report, out, indent=2)
    elif not args.dry_run:
        args.dir.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(raw)
    print(json.dumps({k: v for k, v in report.items() if k not in ("ipu", "r1")}))


if __name__ == "__main__":
    main()
