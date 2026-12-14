"""Offline K1 near-word ablation. Count exposed events, never assume a live veto."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .pcr02_r1_room_transfer import FOLDED, PACK, a, bounds, identity, scene_seed
    from .pcr02_r1_paths import frames, greedy
else:
    from pcr02_r1_room_transfer import FOLDED, PACK, a, bounds, identity, scene_seed
    from pcr02_r1_paths import frames, greedy


def risk(rows, start, end):
    """Three nested screens for a terminal WO with HUA as closest outside rival."""
    first, last = (start-720)//480, (end-720)//480
    if not 0 <= first < last < len(rows) or start != first*480+720 or end != last*480+720:
        raise ValueError("Misaligned K1")
    frame = rows[last]
    if 2330 not in frame or frame[2093] - frame[2330] > 4:
        return 0
    peaks = greedy(rows[first:last+1])
    if [token for _, token in peaks] != [1027, 1401, 1462, 2093]:
        return 1
    i, j, k, n = [pos for pos, _ in peaks]
    if i or n != last-first or n-k < 10:
        return 1
    return 3 if n-k >= max(j-i, k-j)+3 else 2


def measure(replay, audio, offsets, candidate=None):
    counts = Counter()
    for ms in offsets:
        data = a.padded(audio, ms)
        ids, result = a.run(replay, data, expected_model=FOLDED)
        if identity(result) != (FOLDED, PACK):
            raise ValueError("Unexpected model or pack")
        rows = frames(result.stderr, len(data)//2)
        counts.update(trials=1, single_k1=int(ids == [1]), other=int(bool(ids) and ids != [1]))
        before = bounds(result, ids)
        expected = []
        for word, start, end in before:
            if word == 1:
                level = risk(rows, start, end)
                counts.update(k1=1, margin=int(level >= 1), gap=int(level >= 2),
                              relative=int(level >= 3))
                if level == 3:
                    continue
            expected.append((word, start, end))
        if candidate:
            new_ids, new_result = a.run(candidate, data, expected_model=FOLDED)
            if identity(new_result) != (FOLDED, PACK):
                raise ValueError("Unexpected candidate model or pack")
            after = bounds(new_result, new_ids)
            counts.update(changed=int(before != after), unexpected=int(after != expected),
                          after_k1=new_ids.count(1), after_other=new_ids.count(2))
    return counts


def run(job):
    replay, group, pcm, trial, fine, candidate = job
    if trial is None:
        views = {"original": pcm}
    else:
        seed = scene_seed(pcm, trial)
        views = a.render(pcm, seed)
        if fine:
            if sha256(views["room_motor"]).hexdigest() != (
                    "ed6825d9dc558a9cf6dd0823c841082f8b90c11e9a571eb82277c5bbefd95404"):
                raise ValueError("Changed reference scene")
            views["raw"] = pcm
        else:
            views = {key: views[key] for key in ("room", "room_motor")}
    return [(group+"/"+key, sha256(audio).hexdigest(),
             measure(replay, audio, range(0, 30, 1 if fine or trial is None else 5), candidate))
            for key, audio in views.items()]


def jobs(root, replay):
    reviewed = list(a.reviewed(root))
    positives = [(p, v) for _, _, l, p, v in reviewed if l == 1]
    rivals = [(i, p) for g, i, l, p, v in reviewed
              if g == "near-words" and l == 0 and v == "accepted"]
    if (Counter(v for _, v in positives) != {"accepted": 13, "rejected": 22}
            or len(rivals) != 2 or len(dict(rivals)) != 2 or 5 not in dict(rivals)):
        raise ValueError("Unexpected reviewed split")
    yield replay, "focus", dict(rivals)[5], 1, True
    clean, scenes = a.load(root)
    for key, (label, _) in clean.items():
        if label == 1:
            yield replay, "far", scenes["far_motor"][key], None, False
    for pcm, verdict in positives:
        yield replay, verdict, pcm, None, False
        for trial in (2, 3):
            yield replay, verdict, pcm, trial, False
    for i, pcm in rivals:
        for trial in (2, 3):
            yield replay, "focus_new" if i == 5 else "other_near", pcm, trial, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True, help="TRACE and PEAK_TRACE build")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--candidate", type=Path, help="Optional TRACE build with HUA_GAP")
    args = parser.parse_args()
    replay = args.replay.resolve()
    digest = sha256(replay.read_bytes()).hexdigest()
    candidate = args.candidate.resolve() if args.candidate else None
    work = [job+(candidate,) for job in jobs(args.root, replay)]
    if len(work) != 115:
        raise ValueError("Unexpected job count")
    report = dict(replay=digest, jobs=len(work), dry_run=args.dry_run)
    if candidate:
        report["candidate"] = sha256(candidate.read_bytes()).hexdigest()
        if report["candidate"] == digest:
            parser.error("Use distinct builds")
    if not args.dry_run:
        totals = defaultdict(Counter)
        scenes = sha256()
        with ProcessPoolExecutor(4) as pool:
            for batch in pool.map(run, work):
                for key, fingerprint, counts in batch:
                    scenes.update(bytes.fromhex(fingerprint))
                    totals[key].update(counts)
        if sha256(replay.read_bytes()).hexdigest() != digest:
            raise ValueError("Changed replay")
        if candidate and sha256(candidate.read_bytes()).hexdigest() != report["candidate"]:
            raise ValueError("Changed candidate")
        report.update(totals=totals, scene_sha256=scenes.hexdigest())
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
