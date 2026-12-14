"""Alternate paired R1 replay builds and verify exact event and peak bounds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

if __package__:
    from .pcr02_r1_stream import development_clips
    from .pcr02_qivw_pair import parse_replay
else:
    from pcr02_r1_stream import development_clips
    from pcr02_qivw_pair import parse_replay


def inspect(result, pcm, audit):
    hits = parse_replay(result, pcm)
    lines = result.stderr.splitlines()
    bounds = [line for line in lines if line.startswith(b"R1_BOUNDS ")]
    if not hits or len(bounds) != len(hits):
        raise ValueError("Missing event or trace")
    stat, = (line for line in lines if line.startswith(b"bytes="))
    fields = dict(kv.split("=") for kv in stat.decode().split())
    rows = Counter()
    for line in lines:
        if line.startswith(b"R1_AUDIT "):
            token, exact, fallback = map(int, line.split()[1:])
            if not 0 <= token < 2601 or not 1 <= exact <= 2596 or fallback not in (0, 1):
                raise ValueError("Invalid screen audit")
            rows[exact] += 1
            if fallback:
                raise ValueError("Unexpected numeric fallback")
    expected = (len(pcm)//2 - 720)//480 + 1
    if sum(rows.values()) != (expected if audit else 0):
        raise ValueError("Missing or unexpected dense comparison")
    return (result.stdout, bounds, fields["model"], fields["pack"]), int(fields["cpu_ns"]), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "online", "audit"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in ("base", "online", "audit")}
    binaries = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    if len(set(binaries.values())) != 3:
        parser.error("Use three distinct builds")
    pcm = b"".join(data for _, data in development_clips(args.root))
    report = dict(binaries=binaries, pcm=hashlib.sha256(pcm).hexdigest(), samples=len(pcm)//2)
    if not args.dry_run:
        reference = None
        timings = {"online": [], "base": []}
        for name in ["base", "online", "online", "base"] * 2 + ["audit"]:
            result = subprocess.run([paths[name]], input=pcm, capture_output=True, check=True, timeout=300)
            identity, cpu, rows = inspect(result, pcm, name == "audit")
            if reference is None:
                reference = identity
            if reference != identity:
                raise ValueError(f"Event, bounds or weights changed for {name}")
            if name != "audit":
                timings[name].append(cpu)
        count = sum(rows.values())
        report.update(events=len(reference[1]), event_sha256=hashlib.sha256(reference[0]).hexdigest(),
                      audited_frames=count, max_exact=max(rows),
                      mean_exact=sum(k*v for k, v in rows.items())/count, cpu_ns=timings,
                      median_ratio=statistics.median(timings["online"])/statistics.median(timings["base"]))
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
