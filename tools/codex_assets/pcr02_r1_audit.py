"""Check R1 screened classifier parity on the local continuous development streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_r1_stream import datasets, development_clips
else:
    from pcr02_r1_stream import datasets, development_clips


def check(case, programs):
    name, clips = case
    pcm = b"".join(audio for _, audio in clips)
    expected = max(0, (len(pcm) // 2 - 720) // 480 + 1)
    baseline = None
    fallback = exact = 0
    digest = ""
    for kind, program in programs:
        run = subprocess.run([program.resolve()], input=pcm, capture_output=True,
                             check=True, timeout=180)
        lines = run.stderr.splitlines()
        stats = [line for line in lines if line.startswith(b"bytes=")]
        if len(stats) != 1:
            raise ValueError(f"{name}: missing replay stats")
        fields = dict(word.split(b"=", 1) for word in stats[0].split())
        if int(fields[b"bytes"]) != len(pcm) or int(fields[b"events"]) != len(run.stdout.splitlines()):
            raise ValueError(f"{name}: incomplete replay")
        rows = [line for line in lines if line.startswith(b"R1_AUDIT ")]
        if kind == "audit":
            if not expected or len(rows) != expected:
                raise ValueError(f"{name}: expected {expected} audited frames, got {len(rows)}")
            for line in rows:
                best, count, full = map(int, line.split()[1:])
                if not (0 <= best < 2601 and 1 <= count <= 2596 and full in (0, 1)):
                    raise ValueError(f"{name}: malformed audit")
                fallback += full
                exact += count
            digest = hashlib.sha256(b"\n".join(rows)).hexdigest()
        elif rows:
            raise ValueError("Audit cannot be used as a timing candidate or baseline")
        if baseline is None:
            baseline = run.stdout
        if baseline != run.stdout:
            raise ValueError(f"{name}: {kind} events differ")
    return dict(stream=name, frames=expected, exact_rows=exact, fallback_frames=fallback,
                events=len(baseline.splitlines()), audit_sha256=digest,
                event_sha256=hashlib.sha256(baseline).hexdigest())


def compare_isolated(case, programs):
    index, audio, lead, tail = case
    pcm = bytes(lead * 32) + audio + bytes(tail * 32)
    reference = None
    for role, program in programs:
        if role == "audit":
            continue
        run = subprocess.run([program.resolve()], input=pcm, capture_output=True,
                             check=True, timeout=30)
        lines = run.stderr.splitlines()
        stats = [s for s in lines if s.startswith(b"bytes=")]
        bounds = [s for s in lines if s.startswith(b"R1_BOUNDS ")]
        count = len(run.stdout.splitlines())
        if (len(stats) != 1 or len(bounds) != count or
                not stats[0].startswith(f"bytes={len(pcm)} events={count} ".encode())):
            raise ValueError(f"{role}: incomplete clip or missing TRACE")
        observed = (run.stdout, bounds)
        if reference is not None and observed != reference:
            raise ValueError(f"Event or frame mismatch at clip {index}, padding {lead}/{tail}")
        reference = observed
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "baseline", "audit", "candidate"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--isolated", action="store_true",
                        help="Additionally compare TRACE frames and event bytes on 130 clips")
    args = parser.parse_args()
    programs = [("baseline", args.baseline), ("audit", args.audit), ("candidate", args.candidate)]
    identities = {kind: hashlib.sha256(p.read_bytes()).hexdigest() for kind, p in programs}
    if len(set(identities.values())) != 3:
        raise ValueError("Expected three distinct executables")
    cases = list(datasets(args.root))
    cases.append(("qwen20", cases[0][1][:20]))
    isolated = []
    if args.isolated:
        isolated = [(i, pcm, lead, tail)
                    for i, (_, pcm) in enumerate(development_clips(args.root))
                    for lead, tail in ((0, 0), (0, 250), (250, 250))]
    summary = dict(executables=identities, streams=len(cases))
    if isolated:
        summary["isolated"] = len(isolated)
    print(json.dumps(summary))
    if args.dry_run:
        return
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda case: check(case, programs), cases):
            print(json.dumps(row))
        if isolated:
            totals = list(pool.map(lambda case: compare_isolated(case, programs), isolated))
            if not sum(totals):
                raise ValueError("No isolated positive controls")
            print(json.dumps(dict(isolated_verified=len(totals), events=sum(totals))))


if __name__ == "__main__":
    main()
