"""Inspect missing internal K2 peaks without accepting a partial keyword."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_cross_source as cross
else:
    import pcr02_r1_cross_source as cross

X, W = 1462, 2093
FIELD = cross.pack.field


def evidence(frames, peaks):
    """Study all local triples, including those inside longer negative phrases."""
    for i in range(len(peaks)-2):
        triple = peaks[i:i+3]
        shape = cross.shape(triple)
        if shape not in ("XXW", "XWW"):
            continue
        (a, _), (b, _), (c, _) = triple
        token, left, right = (W, a, b) if shape == "XXW" else (X, b, c)
        options = []
        for j in range(left+1, right):
            frame = frames[j]
            if max(frame.values()) != frame[0]:
                continue
            rival = max(v for k, v in frame.items() if k not in (0, token))
            options.append((frame[0]-frame[token], j-a, b-j, c-j, rival-frame[token]))
        final = frames[c]
        yield dict(shape=shape, first=b-a, last=c-b, choices=options,
                   terminal=final[W]-max(v for k, v in final.items() if k != W))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    folder, exe = args.bundle, args.trace.resolve(strict=True)
    cases = FIELD.inputs(folder/"audio", (folder/"manifest.jsonl").read_text().splitlines())
    if any(kind != "development" or k not in (0, 1, 2) for kind, k, _, _ in cases.values()):
        parser.error("Expected labeled development clips")
    digest = sha256(exe.read_bytes()).hexdigest()
    model = cross.rows.identity(cross.rows.PHASE_GUARD)
    print(json.dumps(dict(binary=digest, files=len(cases), cohort=FIELD.cohort_digest(cases),
                          dry_run=args.dry_run, model=model)))
    if args.dry_run:
        return

    def check(job):
        key, (_, k, path, samples) = job
        buf = BytesIO()
        FIELD.stream(path, key, buf)
        trace, events = cross.rows.early.clock.audit.replay(exe, model, buf.getvalue())
        frames = cross.frames(trace.stderr, samples)
        peaks = cross.greedy(frames)
        return dict(key=key, label=k, words=[w for w, _ in events],
                    shape=cross.shape(peaks), triples=list(evidence(frames, peaks)))

    counts = Counter()
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(check, sorted(cases.items())):
            counts[row["label"]] += 1
            if row["triples"]:
                print(json.dumps(row))
    if sha256(exe.read_bytes()).hexdigest() != digest:
        raise ValueError("Trace changed")
    print(json.dumps(dict(checked=counts)))


if __name__ == "__main__":
    main()
