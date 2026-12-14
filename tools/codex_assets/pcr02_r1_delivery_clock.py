"""Compare 5 ms diagnostic and 40 ms business input clocks on development streams."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_field_pair as field, pcr02_pending_native as pending
    from . import pcr02_r1_weak_repeat as audit
    from .pcr02_r1_room_pack import joined
else:
    import pcr02_field_pair as field
    import pcr02_pending_native as pending
    import pcr02_r1_weak_repeat as audit
    from pcr02_r1_room_pack import joined


def measure(lines, fine, blocks, samples, targets):
    if not len(lines) == len(fine) == len(blocks):
        raise ValueError("Incomplete event trace")
    field.validate_delivery(fine, len(lines), samples, step=True)
    field.validate_delivery(blocks, len(lines), samples)
    waits, rounding, crossings = Counter(), Counter(), []
    for line, ready, sent in zip(lines, fine, blocks):
        word, first, last = line
        start, peak = 720 + 480*first, 720 + 480*last
        if (word not in (1, 2) or not 0 <= first <= last or peak > ready or
                sent != min(samples, (ready+639)//640*640)):
            raise ValueError("Inconsistent dependency or callback clock")
        waits[ready-peak] += 1
        rounding[sent-ready] += 1
        for i, (label, left, right) in enumerate(targets):
            if label == word and left < start <= right < sent:
                crossings.append([i, word, peak-right, ready-peak, sent-ready])
                break
    return dict(events=len(lines), wait_samples=waits, rounding_samples=rounding, crossings=crossings)


def compare(exe, pcm, targets):
    block, events = audit.replay(exe, audit.PACK, pcm)
    step = subprocess.run([exe, "--step-live"], input=pcm, capture_output=True,
                          check=True, timeout=30+len(pcm)/32000)
    words, fine = field.observed_delivery(step, len(pcm)//2, "step")
    def trace(proc):
        return [tuple(map(int, line.split()[1:])) for line in proc.stderr.splitlines()
                if line.startswith(b"R1_BOUNDS ")]
    rows = trace(step)
    if (pending.identity(step) != pending.identity(block) or block.stdout != step.stdout
            or rows != trace(block) or words != [k for k, _, _ in rows]
            or any(720 + 480*z != json.loads(raw)["end_sample"]
                   for (_, _, z), raw in zip(rows, step.stdout.splitlines()))):
        raise ValueError("Changed identity, events or bounds")
    return measure(rows, fine, [end for _, end in events], len(pcm)//2, targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    exe = args.replay.resolve()
    binary = sha256(exe.read_bytes()).hexdigest()
    clips = pending.development_clips(args.root)
    report = {}

    def run(key, pcm, targets):
        row = dict(pcm_sha256=sha256(pcm).hexdigest(), samples=len(pcm)//2)
        if not args.dry_run:
            row.update(compare(exe, pcm, targets))
        report[key] = row

    for gap in (0, 300):
        targets, (pcm,) = joined(clips, gap)
        run(f"gap_{gap}", pcm, targets)
    if args.controls:
        for i, pcm, _, target in pending.cases(args.root):
            run(f"control_{i}", pcm, [target])
    if sha256(exe.read_bytes()).hexdigest() != binary:
        raise ValueError("Changed binary")
    print(json.dumps(dict(binary=binary, streams=report, dry_run=args.dry_run), sort_keys=True))


if __name__ == "__main__":
    main()
