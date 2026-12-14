"""Isolated HI-MIA-CW human negatives, with separate padded greeting controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_field_pair as field
    from .pcr02_arm_replay import identity
    from .pcr02_r1_greeting_gap import held_recordings, lp
else:
    import pcr02_field_pair as field
    from pcr02_arm_replay import identity
    from pcr02_r1_greeting_gap import held_recordings, lp


def recordings(root):
    clips = {}
    for speaker, (names, text, pcm) in enumerate(held_recordings(root)):
        terms = set()
        for name in names:
            phrase = text[Path(name).name]
            terms.add(phrase)
            key = sha256(pcm[name]).hexdigest()
            if key in clips:
                raise ValueError("Repeated PCM")
            clips[key] = (speaker, phrase, pcm[name])
        if terms != lp.TERMS:
            raise ValueError("Incomplete phrase coverage")
    if len(clips) != 7006:
        raise ValueError("Incomplete clips")
    return clips


def variants(phrase):
    yield "raw", 0, 0
    if phrase in ("你好", "你好你好"):
        for lead in (0, 10, 20):
            yield f"pad{lead}", lead, 480


def summarize(clips, results):
    rows = {}
    for key, (speaker, phrase, _) in clips.items():
        for mode, _, _ in variants(phrase):
            row = rows.setdefault((phrase, mode), ({}, {}, {}))
            cases, speakers, events = row
            cases[key] = ("human_clip", 0, None, 0)
            speakers[key] = speaker
            events[key] = results[key, mode]
    output = []
    for (phrase, mode), (cases, speakers, events) in sorted(rows.items()):
        metrics, = field.speaker_summary(cases, speakers, events)
        output.append(dict(phrase=phrase, mode=mode, clips=len(cases),
                           triggered=sum(bool(v) for v in events.values()),
                           k1=sum(v.count(1) for v in events.values()),
                           k2=sum(v.count(2) for v in events.values()),
                           speakers=metrics["speakers"], worst=metrics["worst"],
                           mean=metrics["mean"]))
    return output


def positive_control(root, binary):
    if __package__:
        from .pcr02_r1_stream import development_clips
    else:
        from pcr02_r1_stream import development_clips
    active, counts = None, {}
    for label, pcm in development_clips(root):
        if not label:
            continue
        pattern = ""
        for _, lead, tail in variants("你好"):
            data = bytes(lead*32) + pcm + bytes(tail*32)
            proc = subprocess.run([binary, "--live-delivery"], input=data, capture_output=True,
                                  check=True, timeout=30)
            active = field.check_identity(identity(proc), active)
            words, _ = field.observed_delivery(proc, len(data)//2, "block")
            if words not in ([], [label]):
                raise ValueError("Unexpected control callback")
            pattern += str(int(bool(words)))
        group = counts.setdefault(label, {})
        group[pattern] = group.get(pattern, 0) + 1
    if any(not any("1" in pattern for pattern in counts.get(k, {})) for k in (1, 2)):
        raise ValueError("Missing control response")
    return dict(model=active[0], pack=active[1], synthetic_patterns=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--positive-control", action="store_true",
                       help="Run synthetic controls alone, pattern order raw/pad0/pad10/pad20")
    args = parser.parse_args()
    binary = args.replay.resolve(strict=True)
    digest = sha256(binary.read_bytes()).hexdigest()
    if args.positive_control:
        control = positive_control(args.root, binary)
        if sha256(binary.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed replay")
        print(json.dumps(dict(replay_sha256=digest, **control)))
        return
    clips = recordings(args.root)
    jobs = [(key, *spec) for key, (_, phrase, _) in clips.items() for spec in variants(phrase)]
    report = dict(clips=len(clips), jobs=len(jobs), replay_sha256=digest,
                  input_sha256=field.evidence_digest([(key, s, t) for key, (s, t, _) in clips.items()]),
                  inference=not args.dry_run)
    if args.dry_run:
        print(json.dumps(report))
        return

    def probe(job):
        key, mode, lead, tail = job
        pcm = bytes(lead*32) + clips[key][2] + bytes(tail*32)
        proc = subprocess.run([binary, "--live-delivery"], input=pcm, capture_output=True,
                              check=True, timeout=30)
        words, ends = field.observed_delivery(proc, len(pcm)//2, "block")
        return (key, mode), words, ends, identity(proc)

    active = None
    results, trace = {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, words, ends, current in pool.map(probe, jobs):
            active = field.check_identity(current, active)
            results[key] = words
            trace.append((key, words, ends))
    if sha256(binary.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed replay")
    report.update(model=active[0], pack=active[1], events_sha256=field.evidence_digest(trace),
                  results=summarize(clips, results))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
