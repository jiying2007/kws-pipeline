"""Separate pre/post context and grid effects on the fixed mixed development stream."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_r1_soak as soak
    from . import pcr02_qivw_pair as pair
else:
    import pcr02_r1_soak as soak
    import pcr02_qivw_pair as pair


def variants(data, target):
    word, start, stop = target
    left = start // 1920 * 1920 - 96000
    right = stop + 16000
    if left < 0 or not start < stop or right * 2 > len(data):
        raise ValueError("Incomplete context")
    pre = data[2*left:2*start]
    audio = data[2*start:2*stop]
    post = data[2*stop:2*right]
    for shift in (0, 160, 320):
        bounds = word, start-left+shift, stop-left+shift
        for name, a, b, c in (
                ("both", pre, audio, post),
                ("before", pre, audio, bytes(len(post))),
                ("after", bytes(len(pre)), audio, post),
                ("quiet", bytes(len(pre)), audio, bytes(len(post))),
                ("removed", pre, bytes(len(audio)), post)):
            yield name, shift, bytes(2*shift) + a + b + c, bounds


def check(exe, pcm, target):
    result = subprocess.run([exe], input=pcm, capture_output=True, check=True, timeout=30)
    row = soak.score(result, len(pcm)//2, [target], require_control=False)
    if row["extras"]:
        raise ValueError("Unexpected additional event")
    return not row["missed"]


def continuations(groups, audio):
    # Choose by energy only, independently of recognition results.
    from array import array
    import sys

    def energy(buf):
        values = array("h", buf)
        if sys.byteorder != "little":
            values.byteswap()
        return sum(v*v for v in values)

    tails = []
    for names in groups.values():
        candidates = (audio[n][:8960] for n in names if len(audio[n]) >= 8960)
        tails.append(max(candidates, key=energy))
    if len(set(tails)) != len(tails) or bytes(8960) in tails:
        raise ValueError("Duplicate or silent continuation")
    return tails


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--suffixes", action="store_true",
                        help="Replay 64 reset clips with one high-energy 280 ms prefix per speaker")
    args = parser.parse_args()
    exe = args.replay.resolve()
    binary = sha256(exe.read_bytes()).hexdigest()
    groups, audio = soak.load(args.root / "himia-hardneg-20260928")
    probes = [(k, pcm) for k, pcm in soak.development_clips(args.root) if k]
    cases = pair.inputs(args.root)
    subset = [i for i, (k, pcm) in enumerate(probes)
              if cases.get(sha256(pcm).hexdigest()) == (k, pcm)]
    if len(subset) != 38 or len(set(sha256(probes[i][1]).digest() for i in subset)) != 38:
        raise ValueError("Development positives do not match")
    data, targets = soak.assemble([audio[n] for names in groups.values() for n in names], probes)
    digest = sha256(data).hexdigest()
    if digest != "177fac6bc26168010b77680bd7dcf5e021fffeba9599a9cbd43d4e20dd87279f":
        raise ValueError("Unexpected mixed stream")
    report = dict(binary=binary, mixed=digest, subset=subset, inference=not args.dry_run)
    if args.suffixes:
        tails = continuations(groups, audio)
        report["suffix_count"] = len(tails)
        report["suffix_sha256"] = sha256(b"".join(tails)).hexdigest()
        if not args.dry_run:
            def extend(item):
                word, pcm = item
                target = word, 0, len(pcm)//2
                return [check(exe, pcm+s, target) for s in [b"", bytes(8960)] + tails]

            with ThreadPoolExecutor(4) as pool:
                outcomes = list(pool.map(extend, cases.values()))
            report["clips"] = [dict(word=k, raw=row[0], quiet=row[1], recovered=sum(row[2:]))
                               for (k, _), row in zip(cases.values(), outcomes)]
            if sha256(exe.read_bytes()).hexdigest() != binary:
                raise ValueError("Replay changed")
        print(json.dumps(report, sort_keys=True))
        return
    if not args.dry_run:
        def probe(i):
            word, pcm = probes[i]
            values = {}
            for name, shift, buf, target in variants(data, targets[i]):
                hit = check(exe, buf, target)
                if name == "removed" and hit:
                    raise ValueError("Event without probe")
                values[f"{name}_{shift}"] = hit
            if i in subset:
                target = word, 0, len(pcm)//2
                values["reset"] = check(exe, pcm, target)
                values["tail"] = check(exe, pcm + bytes(8960), target)
            return values

        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(probe, range(len(targets))))
        report["misses"] = {key: [i for i, row in enumerate(rows) if key in row and not row[key]]
                            for key in sorted(set().union(*rows)) if not key.startswith("removed")}
        report["removed_checks"] = 3 * len(rows)
        report["k2"] = [i for i, (word, _) in enumerate(probes) if word == 2]
        if sha256(exe.read_bytes()).hexdigest() != binary:
            raise ValueError("Replay changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
