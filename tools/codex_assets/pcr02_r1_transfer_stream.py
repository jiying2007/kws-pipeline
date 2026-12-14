"""Build private paired dual-keyword streams for the five transfer disagreements."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import pcr02_r1_constrained as constrained
    from . import pcr02_r1_room_pack as pack
else:
    import pcr02_r1_constrained as constrained
    import pcr02_r1_room_pack as pack

LOSSES = (
    "d3113c1dd72e1d47f127c631505e17e7488fe1afdb5f07bd0078ebeae17d5266",
    "e988b4a037ac6ded7a0c42ef7349cdb977d74ce7300894d1cc092504f955447c",
)
KEYS = constrained.TRANSFER_POS + LOSSES


def streams(positive, negative, second, aligned):
    """Seven streams. Each K1 follows a near word and a K2 cue, without resets."""
    if (len(positive), len(negative), len(second)) != (5, 3, 35):
        raise ValueError("Incomplete source set")
    for group in range(7):
        pcm = bytearray()
        targets = []
        for index, clip in enumerate(positive):
            i = group * 5 + index
            for label, audio in ((2, second[i]), (0, negative[i % 3]), (1, clip)):
                if not audio or len(audio) % 2:
                    raise ValueError("Invalid PCM16")
                if aligned and label == 1:
                    pcm.extend(bytes(2 * ((-len(pcm)//2) % 480)))
                start = len(pcm)//2
                pcm.extend(audio)
                if label:
                    targets.append([label, start, len(pcm)//2])
        yield targets, [bytes(pcm)]


def compare(batches, binary, variant):
    rows = constrained.rows
    early = rows.early
    model = {"R": early.pack.PACK, "P": rows.identity(rows.PROJECTED),
             "N": rows.identity(rows.CONSTRAINED), "F": rows.identity(rows.PHASE_FIT),
             "G": rows.identity(rows.PHASE_GUARD)}[variant]
    digest = sha256(binary.read_bytes()).hexdigest()
    k1, near, controls, extra = Counter(), Counter(), Counter(), Counter()
    near_controls = Counter()
    k2 = 0
    for group, (targets, (data,)) in enumerate(batches):
        proc, events = early.clock.audit.replay(binary, model, data)
        ids, ends = pack.field.observed_delivery(proc, len(data)//2, "block")
        hits, outside, overlap = pack.field.match_stream(targets, ids, ends, len(data)//2)
        if overlap:
            raise ValueError("Ambiguous callback windows")
        extra.update(outside)
        k2 += sum(i % 2 == 0 for i in hits)
        bounds = early.trace(proc)
        if len(bounds) != len(events):
            raise ValueError("Incomplete acoustic trace")
        for i in range(1, len(targets), 2):
            _, start, stop = targets[i]
            clip = data[2*start:2*stop]
            if sha256(clip).hexdigest() != KEYS[i//2]:
                raise ValueError("Unexpected K1 order")
            # Preserve both the 480-sample hop and the 640-sample callback block.
            isolated = bytes(2*(start % 1920)) + clip
            _, single = early.clock.audit.replay(binary, model, isolated)
            if [k for k, _ in single] not in ([], [1]):
                raise ValueError("Unexpected isolated event")
            controls[f"stream{int(i in hits)}_isolated{int(bool(single))}"] += 1
            k1[KEYS[i//2][:12]] += int(i in hits)
            left = targets[i-1][2]
            count = sum(word == 1 and left < 720+480*first <= 720+480*last <= start
                        for word, first, last in bounds)
            if count:
                near[constrained.TRANSFER_NEG[(group*5+i//2) % 3][:12]] += count
            control = bytes(2*(left % 1920)) + data[2*left:2*start]
            _, triggered = early.clock.audit.replay(binary, model, control)
            if [k for k, _ in triggered] not in ([], [1]):
                raise ValueError("Unexpected isolated near-word event")
            near_controls[f"stream{count}_isolated{int(bool(triggered))}"] += 1
    if sha256(binary.read_bytes()).hexdigest() != digest:
        raise ValueError("Replay changed")
    return dict(binary=digest, model=model, k1=k1, k2=k2, controls=controls,
                extra_callbacks=extra, k1_bounds_between=near, near_controls=near_controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "transfer"):
        parser.add_argument("--" + arg, required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--replay", type=Path, help="Compare continuous and phase-matched isolated K1")
    parser.add_argument("--variant", choices=("R", "P", "N", "F", "G"))
    parser.add_argument("--aligned", action="store_true", help="Pad only before K1 to align its 480-sample hop")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if bool(args.replay) != bool(args.variant):
        parser.error("--variant must accompany --replay only")
    if args.output and (args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir()):
        parser.error("Use an unused private directory path")
    positive = [constrained.fit.read_clip(args.transfer, key) for key in KEYS]
    negative = [constrained.fit.read_clip(args.transfer, key) for key in constrained.TRANSFER_NEG]
    second = [pcm for k, pcm in pack.development_clips(args.root) if k == 2]
    batches = list(streams(positive, negative, second, args.aligned))
    hashes = [sha256(data).hexdigest() for _, (data,) in batches]
    if len(set(hashes)) != 7:
        raise ValueError("Repeated stream")
    report = dict(aligned=args.aligned, dry_run=args.dry_run, streams=hashes)
    if args.replay and not args.dry_run:
        report.update(compare(batches, args.replay.resolve(strict=True), args.variant))
    elif not args.dry_run:
        report.update(pack.package(args.output, batches, 7, feed_only=True, mixed=True))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
