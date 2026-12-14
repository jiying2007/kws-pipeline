"""Compare live K1 veto decisions with offline WO margins on development clips."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_probe import feature, identity, reviewed, RATES, transform
    from .pcr02_r1_tail import parse_delivery
else:
    from pcr02_r1_probe import feature, identity, reviewed, RATES, transform
    from pcr02_r1_tail import parse_delivery


def outcome(before, after, veto):
    if not before:
        if veto:
            raise ValueError("No event to veto")
        return "added" if after else "empty"
    if not after:
        return "removed" if veto else "unexpected_loss"
    if before == after:
        return "missed_veto" if veto else "unchanged"
    return "replaced" if veto else "unexpected_shift"


def predict(result, row, noon_only):
    if row is None or row[0] > 3:
        return False
    if not noon_only:
        return True
    end = json.loads(result.stdout)["end_sample"]
    index = (end - 720) // 480
    noon, surname, house = [tuple(map(float, line.split()[1:]))
                            for line in result.stderr.splitlines() if line.startswith(b"R1_WU ")][index]
    return noon > surname and noon > house


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "probe", "candidate", "ffmpeg"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--noon-only", action="store_true", help="Only count strict noon wins")
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.probe, args.candidate, args.ffmpeg)]

    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]

    initial = hashes()
    if initial[0] == initial[1]:
        parser.error("Need distinct replays")
    cases = {}
    for i, (group, j, label, pcm, verdict) in enumerate(reviewed(args.root)):
        if label == 1 or (group == "near-words" and j in (1, 3, 5)):
            cases[i] = (("k1" if label else "wu") + "_" + verdict, pcm)
    counts = Counter(group for group, _ in cases.values())
    if counts != {"k1_accepted": 13, "k1_rejected": 22, "wu_accepted": 2, "wu_rejected": 1}:
        raise ValueError("Unexpected review coverage")
    report = dict(binaries=initial, sources=counts, inference=not args.dry_run, noon_only=args.noon_only,
                  trials=len(cases)*len(RATES)*30, changes=[], groups={})
    if args.dry_run:
        print(json.dumps(report))
        return

    def run(job):
        i, pad, audio = job
        pcm = bytes(pad*32) + audio + bytes(8960)
        results = [subprocess.run([p, "--delivery"], input=pcm, capture_output=True,
                                  check=True, timeout=90) for p in paths[:2]]
        ids = identity(results[0])
        if ids != identity(results[1]):
            raise ValueError("Model or pack mismatch")
        before, after = [parse_delivery(r, pcm) for r in results]
        row = feature(results[0], pcm)
        status = outcome(before, after, predict(results[0], row, args.noon_only))
        return i, pad, status, ids, sha256(pcm).digest(), before, after

    digest = sha256()
    with ThreadPoolExecutor(3) as pool:
        for rate in RATES:
            batch = [(i, transform(p, rate, paths[2])) for i, (_, p) in cases.items()]
            jobs = [(i, pad, p) for i, p in batch for pad in range(30)]
            for i, pad, status, ids, key, before, after in pool.map(run, jobs):
                if report.setdefault("identity", ids) != ids:
                    raise ValueError("Model changed")
                digest.update(key)
                group = report["groups"].setdefault(cases[i][0], Counter())
                group.update([status])
                if status not in ("empty", "unchanged"):
                    report["changes"].append([i, rate, pad, status, before, after])
    if hashes() != initial:
        raise ValueError("Binary changed")
    report["digest"] = digest.hexdigest()
    print(json.dumps(report))


if __name__ == "__main__":
    main()
