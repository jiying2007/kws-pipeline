"""Factor model hop, input block and feed partition on fixed development clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_transfer_stream as stream
else:
    import pcr02_r1_transfer_stream as stream

fit = stream.constrained
early = fit.early
KEYS = stream.KEYS + fit.TRANSFER_NEG


def probe(binary, pcm, model):
    audit = early.clock.audit
    result, events = audit.replay(binary, model, pcm)
    bounds = early.trace(result)
    if [k for k, _ in events] not in ([], [1]) or len(bounds) != len(events):
        raise ValueError("Unexpected K1 trace")
    for mode in ("split", "step"):
        _, other = audit.fit.s.a.run(binary, pcm, "--" + mode + "-live", expected_model=model)
        ids, ends = stream.pack.field.observed_delivery(other, len(pcm)//2, mode)
        if (audit.fit.s.t.identity(other) != (model, audit.fit.s.t.PACK)
                or result.stdout != other.stdout or early.trace(other) != bounds):
            raise ValueError("Feed partition changed event or trace")
        rounded = [min((end+639)//640*640, len(pcm)//2) for end in ends]
        if list(zip(ids, rounded)) != events:
            raise ValueError("Callback block mismatch")
    return bounds


def normalized(bounds, offset):
    return [(word, 720+480*first-offset, 720+480*last-offset)
            for word, first, last in bounds]


def history(binary, model, pcm):
    """Keep hop and callback residues fixed, varying only leading silence."""
    def check(offset):
        data = bytes(offset*2) + pcm + bytes(16000)
        _, events = early.clock.audit.replay(binary, model, data)
        if [k for k, _ in events] not in ([], [1]):
            raise ValueError("Unexpected near-word events")
        return bool(events)

    with ThreadPoolExecutor(4) as pool:
        result = {}
        for cycles in (0, 1, 2, 3, 4, 5, 10, 20, 50):
            residues = range(350, 366)
            hits = pool.map(check, (cycles*1920 + r for r in residues))
            result[cycles] = [r for r, triggered in zip(residues, hits) if triggered]
        return result


def near_word(root):
    label, pcm = stream.pack.development_clips(root)[113]
    if label != 0 or sha256(pcm).hexdigest() != "9fd473ac1762964b60d6e51cc57f543206fc5058f7673f94ecfc017273b0ed78":
        raise ValueError("Expected near word 113")
    return pcm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--transfer", type=Path)
    group.add_argument("--history-root", type=Path, help="Development root for near word 113 silence sweep")
    parser.add_argument("--replay", type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--phase-fit", action="store_true", help="Require F instead of N")
    variant.add_argument("--phase-guard", action="store_true", help="Require G instead of N")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    binary = args.replay.resolve(strict=True)
    digest = sha256(binary.read_bytes()).hexdigest()
    model = fit.rows.identity(fit.rows.PHASE_GUARD if args.phase_guard else
                              fit.rows.PHASE_FIT if args.phase_fit else fit.rows.CONSTRAINED)
    report = dict(binary=digest, model=model, dry_run=args.dry_run)
    if args.history_root:
        pcm = near_word(args.history_root)
        report.update(pcm=sha256(pcm).hexdigest())
        if not args.dry_run:
            report.update(history=history(binary, model, pcm))
    else:
        clips = [fit.fit.read_clip(args.transfer, k) for k in KEYS]
    if args.transfer and not args.dry_run:
        def check(job):
            pcm, offset = job
            data = bytes(offset*2) + pcm
            return normalized(probe(binary, data, model), offset)

        table = {}
        with ThreadPoolExecutor(4) as pool:
            for key, pcm in zip(KEYS, clips):
                # Cross 30 hop phases with four callback alignments.
                jobs = [(pcm, phase + shift) for phase in range(0, 480, 16)
                        for shift in (0, 480, 960, 1440)]
                results = list(pool.map(check, jobs))
                groups = [results[i:i+4] for i in range(0, len(results), 4)]
                table[key[:12]] = dict(
                    hits=[sum(bool(g[i]) for g in groups) for i in range(4)],
                    decision_changes=sum(len(set(map(bool, g))) != 1 for g in groups),
                    trace_changes=sum(any(b != g[0] for b in g) for g in groups),
                    hit_ms=[i for i, g in enumerate(groups) if g[0]])
        report.update(clips=table, windows=len(clips)*120)
    if digest != sha256(binary.read_bytes()).hexdigest():
        raise ValueError("Binary changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
