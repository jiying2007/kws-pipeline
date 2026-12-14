"""Measure live delivery after synthetic clips followed by active human greetings."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_human_terms import field, identity, recordings
    from .pcr02_r1_stream import development_clips
else:
    from pcr02_r1_human_terms import field, identity, recordings
    from pcr02_r1_stream import development_clips


def active_tail(pcm):
    # First 10 ms block at least 20 dB below peak power or louder.
    import struct
    energy = [sum(x*x for x in block)
              for block in struct.iter_unpack("<160h", pcm[:len(pcm)//320*320])]
    peak = max(energy, default=0)
    if not peak:
        return None
    start = next(i for i, e in enumerate(energy) if e*100 >= peak)
    tail = pcm[start*320:(start+48)*320]
    return tail if len(tail) == 48*320 else None


def greetings(root):
    chosen = {}
    for key, (speaker, phrase, pcm) in sorted(recordings(root).items()):
        if phrase == "你好" and speaker not in chosen:
            tail = active_tail(pcm)
            if tail:
                chosen[speaker] = tail
    tails = [chosen[i] for i in sorted(chosen)]
    if len(set(tails)) != 15 or len(tails) != 15:
        raise ValueError("Missing distinct greetings")
    return tails


def check_clock(words, ends, stepped, fine, samples):
    if words != stepped or ends != [min(samples, (n+639)//640*640) for n in fine]:
        raise ValueError("Delivery is not block rounding")


def evaluate(binary, pcm, dual):
    def run(flag, mode):
        proc = subprocess.run([binary, flag], input=pcm, capture_output=True,
                              check=True, timeout=30)
        words, ends = field.observed_delivery(proc, len(pcm)//2, mode)
        return words, ends, identity(proc), proc.stdout
    words, ends, active, events = run("--live-delivery", "block")
    fine = []
    if dual:
        stepped, fine, current, trace = run("--step-live", "step")
        field.check_identity(current, active)
        check_clock(words, ends, stepped, fine, len(pcm)//2)
        if events != trace:
            raise ValueError("Changed event data")
    return words, ends, fine, active


def category(label, raw, quiet):
    if not label:
        return "negative"
    if raw and not quiet:
        raise ValueError("Lost raw control")
    return "early" if raw else "late" if quiet else "miss"


def experiment(binary, clips, tails):
    active, controls, counts, trace = None, {}, Counter(), []
    for i, (label, audio) in enumerate(clips):
        raw, _, _, current = evaluate(binary, audio, False)
        active = field.check_identity(current, active)
        quiet, ends, fine, current = evaluate(binary, audio+bytes(480*32), True)
        field.check_identity(current, active)
        if any(v and (not label or v != [label]) for v in (raw, quiet)):
            raise ValueError("Unexpected control")
        group = category(label, raw, quiet)
        counts[group] += 1
        controls[i] = group, ends, fine
        trace.append((i, raw, quiet, ends, fine))
    if not counts["late"] or not counts["early"]:
        raise ValueError("Missing positive controls")

    def probe(job):
        i, speaker, gap = job
        label, audio = clips[i]
        group = controls[i][0]
        data = audio + bytes(gap*32) + tails[speaker][:32*(480-gap)]
        words, ends, fine, current = evaluate(binary, data, group in ("late", "miss"))
        field.check_identity(current, active)
        return job, words, ends, fine

    jobs = [(i, s, gap) for i in controls for s in range(len(tails))
            for gap in ((0, 40, 80) if controls[i][0] in ("late", "miss") else (0,))]
    rows, offsets, shifted = {}, {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for job, words, ends, fine in pool.map(probe, jobs):
            i, speaker, gap = job
            group, prior, prior_fine = controls[i]
            label, audio = clips[i]
            row = rows.setdefault(f"{group}-{gap}", Counter())
            row["jobs"] += 1
            trace.append((job, words, ends, fine))
            if not words:
                row["empty"] += 1
            elif not label or words != [label]:
                row["unexpected"] += 1
            else:
                row["hit"] += 1
                if prior and prior != ends:
                    row["block_changed"] += 1
                if prior_fine and fine and prior_fine != fine:
                    row["step_changed"] += 1
            if group == "late":
                key = str(i)
                offsets[key] = [label, prior_fine[0]-len(audio)//2, prior[0]-len(audio)//2]
            if (bool(words) != bool(prior) or words and words != [label]
                    or prior != ends or fine and prior_fine != fine):
                shifted.setdefault(f"{i}-{gap}", Counter())[str((tuple(words), tuple(ends), tuple(fine)))] += 1
    return dict(model=active[0], pack=active[1], controls=counts, rows=rows,
                late_samples=offsets, changed=shifted, events_sha256=field.evidence_digest(trace))


def focus(binary, clips, tails):
    """Sweep the two observed losses without changing the source cut."""
    label, audio = clips[128]
    words, _, _, active = evaluate(binary, audio+bytes(480*32), True)
    if label != 2 or words != [2]:
        raise ValueError("Missing K2 control")

    def trial(job):
        speaker, gap = job
        data = audio + bytes(gap*32) + tails[speaker][:32*(480-gap)]
        words, ends, fine, current = evaluate(binary, data, True)
        field.check_identity(current, active)
        if words not in ([], [label]):
            raise ValueError("Unexpected event")
        return speaker, gap, ends, fine

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(trial, [(s, gap) for s in range(len(tails)) for gap in range(0, 81, 5)]))
    return dict(model=active[0], pack=active[1], jobs=len(rows),
                missed=[[s, gap] for s, gap, ends, _ in rows if not ends],
                offsets=Counter(ends[0]-len(audio)//2 for _, _, ends, _ in rows if ends),
                events_sha256=field.evidence_digest(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--focus", action="store_true", help="Sweep clip 128 at 5 ms gap intervals")
    args = parser.parse_args()
    binary = args.replay.resolve(strict=True)
    digest = sha256(binary.read_bytes()).hexdigest()
    clips, tails = development_clips(args.root), greetings(args.root)
    report = dict(replay_sha256=digest, suffix_sha256=sha256(b"".join(tails)).hexdigest(),
                  input_sha256=field.evidence_digest([(w, sha256(p).hexdigest()) for w, p in clips]),
                  inference=not args.dry_run)
    if not args.dry_run:
        report.update((focus if args.focus else experiment)(binary, clips, tails))
        if digest != sha256(binary.read_bytes()).hexdigest():
            raise ValueError("Changed replay")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
