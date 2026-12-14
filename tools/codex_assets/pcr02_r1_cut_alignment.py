"""Test whether ASR on a cut agrees with ASR on its isolated prefix and suffix."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

if __package__:
    from . import pcr02_r1_first_blank as f, pcr02_r1_partial as partial
else:
    import pcr02_r1_first_blank as f
    import pcr02_r1_partial as partial

s = f.s
FULL = "小窝小窝"
PAIR = "小窝"
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "integration/pcr02/r1_asr_batch.c"


def recognize(root, clips):
    cmd = partial.recognizer(root)
    base = cmd[0].parents[1].resolve()
    s.a.verified(base / "include/sherpa-onnx/c-api/c-api.h",
                 "2a1b95084be8fd1deb3228fcad2fd3f7f0258b64582f7402281ec174c7b7f4ce")
    s.a.verified(base / "lib/libsherpa-onnx-c-api.so",
                 "b8351ca1632571ac108adbb317bcc4bf7cfe84b72690e3017316b0da3e1e344f")
    if sys.byteorder != "little" or any(not 3200 <= len(p) <= 960000 or len(p)%2 for p in clips):
        raise ValueError("Expected bounded mono PCM16LE")
    payload = b"".join(struct.pack("<I", len(p)//2) + p for p in clips) + bytes(4)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "asr"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", base/"include", SOURCE, "-L", base/"lib", "-lsherpa-onnx-c-api",
                        "-Xlinker", "-rpath", "-Xlinker", base/"lib", "-o", exe],
                       check=True, timeout=60)
        result = subprocess.run([exe, *(x.split("=", 1)[1] for x in cmd[1:3])],
                                input=payload, capture_output=True, timeout=1200, check=True)
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    if len(rows) != len(clips) or any(not isinstance(row["text"], str) for row in rows):
        raise ValueError("Incomplete ASR batch")
    return {p: row["text"].strip() for p, row in zip(clips, rows)}


def pieces(pcm, dx, gap, challenge):
    middle = f.quiet_cut(pcm)
    left = f.quiet_cut(pcm[:middle]) + dx*32
    if not 0 < left < middle < len(pcm) or gap < 0:
        raise ValueError("Invalid cut")
    prefix, suffix = pcm[:left], pcm[middle:]
    lead = bytes(14 if challenge else 0)
    return prefix, suffix, lead + prefix + bytes(32*gap) + suffix


def shorten(prefix, full, challenge, ms):
    lead = 14 if challenge else 0
    end = lead + len(prefix)
    if not 0 <= ms*32 <= len(prefix) or full[lead:end] != prefix:
        raise ValueError("Mismatched retained prefix")
    return full[:end-ms*32] + bytes(ms*32) + full[end:]


def inputs(root, sweep):
    cases = f.k.select(s.a.load(root)[0], s.a.reviewed(root), s.v.sources(root)[0])
    for key, (_, label, pcm) in sorted(cases.items()):
        if label != 2 or (sweep and key != ("development64", 35)):
            continue
        for extra, challenge in ((False, False), (True, False), (False, True)):
            for dx, gap, clip in f.edits(pcm, extra, challenge):
                if sweep and (dx, gap) not in ((60, 120), (45, 150)):
                    continue
                prefix, suffix, full = pieces(pcm, dx, gap, challenge)
                if clip != full:
                    raise ValueError("Cut mismatch")
                for ms in (range(0, 151, 10) if sweep else (0,)):
                    yield key, dx, gap, ms, pcm, prefix[:len(prefix)-ms*32], suffix, shorten(
                        prefix, full, challenge, ms)


def replay(paths, clip, phases=False, label=0):
    counts = Counter()
    changes = []
    for offset in range(480 if phases else 30):
        pcm = bytes(2*offset) + s.a.padded(clip) if phases else s.a.padded(clip, offset)
        pair = []
        for path in paths:
            ids, proc = s.a.run(path, pcm, expected_model=s.t.FOLDED)
            if s.t.identity(proc) != (s.t.FOLDED, s.t.PACK):
                raise ValueError("Replay identity drift")
            pair.append(s.t.bounds(proc, ids))
        counts.update(s.t.metrics(label, *pair))
        if pair[0] != pair[1]:
            changes.append((offset, *pair))
    return counts, changes


def classify(prefix, suffix, full):
    if None in (prefix, suffix, full):
        return "too_short"
    if full != FULL:
        return "other"
    return "pair_pair" if (prefix, suffix) == (PAIR, PAIR) else "context"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "candidate"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--intact", action="store_true",
                      help="Compare all original K2 clips at 480 sample offsets each")
    parser.add_argument("--phases", action="store_true",
                        help="Check the first three sweep lengths at all 480 sample phases")
    args = parser.parse_args()
    if args.phases and not args.sweep:
        parser.error("--phases requires --sweep")
    paths = args.baseline, args.candidate
    def binaries():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    hashes = binaries()
    if args.intact:
        cases = f.k.select(s.a.load(args.root)[0], s.a.reviewed(args.root), s.v.sources(args.root)[0])
        originals = [(key, pcm) for key, (_, label, pcm) in sorted(cases.items()) if label == 2]
        if hashes[0] == hashes[1] or len(originals) != 16:
            raise ValueError("Need distinct builds and all 16 K2 sources")
        report = dict(dry_run=args.dry_run, binaries=hashes, offset_unit="samples", phases=480,
                      sources=[(key, sha256(pcm).hexdigest()) for key, pcm in originals])
        if not args.dry_run:
            totals = Counter()
            rows = []
            with ThreadPoolExecutor(4) as pool:
                results = pool.map(lambda row: replay(paths, row[1], True, 2), originals)
                for (key, _), (counts, delta) in zip(originals, results):
                    totals.update(counts)
                    rows.append((key, counts, delta))
            if hashes != binaries() or totals["total"] != 16*480:
                raise ValueError("Incomplete intact replay")
            report.update(totals=totals, rows=rows)
        print(json.dumps(report, sort_keys=True))
        return
    cases = list(inputs(args.root, args.sweep))
    if hashes[0] == hashes[1] or len(cases) != (32 if args.sweep else 224):
        raise ValueError("Need distinct builds and complete controls")
    if args.phases:
        cases = [row for row in cases if row[3] <= 20]
        if len(cases) != 6:
            raise ValueError("Incomplete phase controls")
    clips = list(dict.fromkeys(p for row in cases for p in row[4:]))
    report = dict(dry_run=args.dry_run, sweep=args.sweep, cases=len(cases), binaries=hashes,
                  offset_unit="samples" if args.phases else "ms",
                  clips=len(clips), digest=sha256(b"".join(sha256(p).digest() for p in clips)).hexdigest())
    if not args.dry_run:
        # Skip isolated fragments below 100 ms. Never pad or discard a joined trial.
        if any(min(len(row[4]), len(row[7])) < 3200 for row in cases):
            raise ValueError("Unexpected short source or joined trial")
        texts = recognize(args.root, [p for p in clips if len(p) >= 3200])
        report["skipped_fragments"] = len(clips) - len(texts)
        totals, changes, rows = defaultdict(Counter), [], []
        with ThreadPoolExecutor(4) as pool:
            results = pool.map(lambda case: replay(paths, case[-1], args.phases), cases)
            for case, (counts, delta) in zip(cases, results):
                key, dx, gap, ms, pcm, prefix, suffix, full = case
                labels = [texts.get(p) for p in (pcm, prefix, suffix, full)]
                category = classify(*labels[1:])
                for group in ("all", category):
                    totals[group].update(counts)
                    totals[group].update(cases=1, active=int(counts["trigger"]>0))
                if delta:
                    changes.append((key, dx, gap, ms, labels, delta))
                if args.sweep:
                    rows.append((dx, ms, *labels[1:], counts["base_trigger"], counts["trigger"]))
        if hashes != binaries() or totals["all"]["total"] != len(cases)*(480 if args.phases else 30):
            raise ValueError("Incomplete replay")
        report.update(totals=totals, changes=changes, rows=rows,
                      originals=Counter(texts[p] for p in {case[4] for case in cases}))
    print(json.dumps(report, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
