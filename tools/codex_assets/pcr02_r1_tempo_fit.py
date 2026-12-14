"""Noncommercial host-only CTC study. No saved weights, PCM or hidden vectors."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_secondary as s, pcr02_r1_feed_only as feed
    from . import pcr02_r1_wu_pause as pause
    from .pcr02_r1_stream import shuffled_datasets
    from .pcr02_r1_tempo import transform, development_clips
else:
    import pcr02_r1_secondary as s
    import pcr02_r1_feed_only as feed
    import pcr02_r1_wu_pause as pause
    from pcr02_r1_stream import shuffled_datasets
    from pcr02_r1_tempo import transform, development_clips


def project(raw, delta):
    if len(delta) != 2256 or any(struct.unpack_from("<141d", delta)):
        raise ValueError("Only WO may change")
    bias = 88 + 390474*4 + 2601*140 + 4 + 2601*8 + 2093*4
    original = struct.unpack("<140f", raw[-560:]) + struct.unpack_from("<f", raw, bias)
    return struct.pack("<141f", *(x+y for x, y in zip(original, struct.unpack_from("<141d", delta, 1128))))


def invoke(exe, pcm, row=None, *, targets=None):
    mode = "--tempo-live" if row is not None else "--tempo-features"
    _, proc = s.a.run(exe, pcm, mode, row or b"", expected_model=s.t.FOLDED)
    if s.t.identity(proc) != (s.t.FOLDED, s.t.PACK):
        raise ValueError("Unexpected model or frontend")
    ids, ends = feed.field.observed_delivery(proc, len(pcm)//2, "block")
    counts, = [line.split()[1:] for line in proc.stderr.splitlines() if line.startswith(b"TEMPO_COUNTS ")]
    frames, eligible, changed = map(int, counts)
    if frames != (len(pcm)//2-720)//480+1 or not 0 <= eligible == changed <= frames:
        raise ValueError("Incomplete projection")
    if row is not None:
        trace = proc.stdout, list(zip(ids, ends)), [line for line in proc.stderr.splitlines()
                                                   if line.startswith(b"R1_BOUNDS ")]
        if targets is not None:
            return trace, s.soak.score(proc, len(pcm)//2, targets)
        return trace
    rows = [list(map(float, line.split()[1:])) for line in proc.stderr.splitlines()
            if line.startswith(b"TEMPO_FRAME ")]
    if eligible or len(rows) != frames or any(len(v) != 142 or v[0] for v in rows):
        raise ValueError("Unexpected selector or incomplete training frames")
    return rows


def train(torch, raw, exe, train_rows, ffmpeg):
    q, scales, bias, exact = s.a.classifier(torch, bytearray(raw))
    cache = {}
    digest = sha256()
    for i, _, seq, pcm in train_rows:
        rates = (None, 80, 90) if seq[0] == 3 else (None,)
        for rate in rates:
            audio = transform(pcm, rate, ffmpeg) + bytes(16000)
            digest.update(sha256(audio).digest())
            values = torch.tensor(invoke(exe, audio), dtype=torch.float64)
            x = values[:, 2:]
            scores = (x @ q.T) * scales + bias
            scores[:, list(s.a.KEEP)] = -torch.inf
            torch.testing.assert_close(scores.amax(1), values[:, 1], atol=1e-8, rtol=0)
            keep = x @ exact.T + bias[list(s.a.KEEP)]
            base = torch.cat((keep, scores.logsumexp(1, keepdim=True)), 1)
            cache[i, rate] = torch.cat((x, torch.ones_like(x[:, :1])), 1), base, seq
    models, stats = {}, {}
    for name, include, augment in (("clean", False, False), ("slow", False, True), ("seen", True, True)):
        selected = [i for i, voice, seq, _ in train_rows if (include or voice != "Uncle_Fu") and seq[0] == 3]
        anchors = [cache[i, None] for i, voice, _, _ in train_rows if include or voice != "Uncle_Fu"]
        samples = [cache[i, rate] for i in selected for rate in ((None, 80, 90) if augment else (None,))]
        delta, record = s.a.fit(torch, samples, anchors, wo_only=True)
        models[name] = project(raw, delta)
        stats[name] = dict(record, row=sha256(models[name]).hexdigest(), anchors=len(anchors))
    return models, stats, digest.hexdigest()


def schedule(root, train_rows, ffmpeg):
    seen = {pcm for _, _, _, pcm in train_rows}
    for group, i, word, audio, verdict in s.split(s.a.reviewed(root), train_rows):
        if audio in seen:
            raise ValueError("Training overlap")
        for rate in ((None, 80) if word else (None,)):
            x = transform(audio, rate, ffmpeg)
            for phase in (0, 10, 20):
                yield f"K{word}/{verdict}/{rate}", (group, i, phase), word, bytes(phase*32)+x+bytes(16000)
    focus = [p for w, p in development_clips(root) if w][43]
    if [i for i, v, _, p in train_rows if p == focus and v == "Uncle_Fu"] != [9]:
        raise ValueError("Focus identity changed")
    for phase in range(30):
        yield "focus", ("train", 9, phase), 2, bytes(phase*32)+focus+bytes(16000)


def near_words(root):
    for (_, index, _, offset), intact, muted in pause.cases(root, True):
        for kind, audio in (("intact", intact), ("muted", muted)):
            yield f"near/{index}/{kind}", ("near-words", index, offset), 0, audio


def blend(control, slow, eighths):
    if type(eighths) is not int or not 1 <= eighths <= 8:
        raise ValueError("Expected 1 to 8 eighths")
    pairs = zip(struct.unpack("<141f", control), struct.unpack("<141f", slow))
    return struct.pack("<141f", *(a + (b-a)*eighths/8 for a, b in pairs))


def paired_changes(control, candidate):
    before = set(control["missed"])
    after = set(candidate["missed"])
    old = Counter(map(tuple, control["extras"]))
    new = Counter(map(tuple, candidate["extras"]))
    return dict(gained=sorted(before-after), lost=sorted(after-before),
                added_extras=sorted((new-old).elements()), removed_extras=sorted((old-new).elements()))


def stream_report(root, baseline, study, control, slow, offset=0):
    def evaluate(item):
        name, clips = item
        pcm = b"".join(audio for _, audio in clips)
        targets, start = [], 0
        for word, audio in clips:
            end = start + len(audio)//2
            if word:
                targets.append((word, start, end))
            start = end
        result = {"pcm": sha256(pcm).hexdigest()}
        for mode, row in (("control", control), ("slow", slow)):
            trace, report = invoke(study, pcm, row, targets=targets)
            if mode == "control" and trace != feed.observe([baseline], "--live-delivery", "block", pcm):
                raise ValueError("Unmatched stream control")
            result[mode] = report
        result["changes"] = paired_changes(result["control"], result["slow"])
        return name, result

    with ThreadPoolExecutor(3) as pool:
        jobs = (item for i, item in enumerate(shuffled_datasets(root, offset + 8)) if i >= offset)
        return dict(pool.map(evaluate, jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "study", "model", "ffmpeg"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--slow-eighths", type=int, choices=range(1, 9),
                        help="Only evaluate this fraction of the slow FP32 update")
    parser.add_argument("--next-orders", action="store_true", help="Use stream orders 8 through 15")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--near-words", action="store_true", help="Audit slow-only training on fine K1 negatives")
    modes.add_argument("--streams", action="store_true", help="Compare eight shuffled development streams")
    args = parser.parse_args()
    if args.next_orders and not args.streams:
        parser.error("--next-orders requires --streams")
    paths = [p.resolve(strict=True) for p in (args.baseline, args.study, args.model, args.ffmpeg)]

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]

    initial = hashes()
    raw = paths[2].read_bytes()
    if sha256(raw).hexdigest() != s.t.FOLDED or initial[0] == initial[1]:
        parser.error("Expected folded model and separate study")
    train_rows = [r for r in s.a.corpus(args.root)[0] if r[2][0] in (3, 4)]
    if [i for i, *_ in train_rows] != [1, 2, 5, 6, 9, 17, 18, 21, 22]:
        raise ValueError("Training rows changed")
    jobs = [] if args.streams else list(near_words(args.root) if args.near_words else
                                      schedule(args.root, train_rows, paths[3]))
    digest = sha256()
    for _, _, _, audio in jobs:
        digest.update(sha256(audio).digest())
    result = dict(inputs=initial, trials=len(jobs), evaluation=digest.hexdigest())
    if args.streams:
        result["trials"] = 8
        result["first_order"] = 8 if args.next_orders else 0
        del result["evaluation"]
    if args.slow_eighths:
        result["slow_eighths"] = args.slow_eighths
    if not args.dry_run:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        models, stats, data = train(torch, raw, paths[1], train_rows, paths[3])
        if args.near_words:
            models = {"slow": models["slow"]}
        control = project(raw, bytes(2256))
        if args.slow_eighths:
            models = {"slow": blend(control, models["slow"], args.slow_eighths)}
            result["evaluated_row"] = sha256(models["slow"]).hexdigest()
        if args.streams:
            result["streams"] = stream_report(args.root, paths[0], paths[1], control, models["slow"],
                                              result["first_order"])
        result.update(fits=stats, training=data, torch=torch.__version__, totals={}, changes=[])

        def evaluate(job):
            group, key, word, audio = job
            base = feed.observe([paths[0]], "--live-delivery", "block", audio)
            if base != invoke(paths[1], audio, control):
                raise ValueError("Unmatched projection control")
            return group, key, word, base[1], {k: invoke(paths[1], audio, v)[1] for k, v in models.items()}

        with ThreadPoolExecutor(4) as pool:
            for group, key, word, before, models_out in pool.map(evaluate, jobs):
                counts = result["totals"].setdefault(group, Counter())
                counts["trials"] += 1
                for name, events in dict(base=before, **models_out).items():
                    ids = [w for w, _ in events]
                    counts[name] += int(ids == [word] if word else bool(ids))
                    if word and ids and ids != [word]:
                        counts[name+"_wrong"] += 1
                    if events != before:
                        result["changes"].append([group, key, name, before, events])
    if hashes() != initial:
        raise ValueError("Inputs changed")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
