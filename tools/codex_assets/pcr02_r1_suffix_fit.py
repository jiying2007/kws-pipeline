"""Offline K2 WO ridge probe on fixed development windows, no weight export."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import struct

if __package__:
    from . import pcr02_r1_primary_offset as study
    from .pcr02_r1_projected import read_clip
else:
    import pcr02_r1_primary_offset as study
    from pcr02_r1_projected import read_clip


DUAL = "77b4914d56261a61a90b06796f61ab3319a49f1ed265f56371cd778595981937"
PACKED_EVENT = "c08b53acf6c8cf7c10cc8a60cbdcf9ac48706f8a5381b4d833152133f27da719"
TERMINAL_EVENT = "f445c5124c4704a7aa601b4d54c4eb037eb0f2a4dcddee515a2b11c6c4f36c2a"
PACKED_ROW = "2b58109a8582c2fcfe81557e246c99b7d3dbd2930750f8e642b82ffb73e24dfc"
ROOM_LOSSES = (
    (
        "816902e953de58339bd824abc87f77931a0f4a1dec227a442a219e13edc0f564",
        "9b6dc73ce4fb6b6ec60092d1501c03e7fcd6ea8c8532a28d9fbbbc0d58b9978c",
        "c11dff5975d7099633b5979e872a24503d5bbb628786f555b7aa889e3ea12c51",
        "e0639f0f7398ccc16864eddf1ea28c7de748bf228ee7d8f3eea007928d13536e",
    ),
    (
        "3df28422cd59ab48f4daff897adc71c3c7c2d6a7b1c1036d45494619125de132",
        "db953e42b4c93b31f911049b79899c1809ce233bfb782fd8731516dec6210ef5",
    ),
)


def solve(targets, guards, fixed=()):
    import numpy as np
    x, g = np.asarray(targets, dtype=float), np.asarray(guards, dtype=float)
    if x.ndim != 2 or g.ndim != 2 or x.shape[1] != 140 or g.shape[1] != 140:
        raise ValueError("Unexpected hidden dimension")
    # Raise selected WO peaks by two logit units and suppress changes on guards.
    system = x.T @ x + 16 * (g.T @ g) + np.eye(140)
    rhs = 2*x.sum(axis=0)
    if not len(fixed):
        return np.linalg.solve(system, rhs)
    # Restrict updates to the null space of the first WO transition frames.
    basis = np.asarray(fixed, dtype=float)
    if basis.ndim != 2 or basis.shape[1] != 140 or np.linalg.matrix_rank(basis) != len(basis):
        raise ValueError("Invalid or dependent protected frames")
    q = np.linalg.qr(basis.T, mode="complete")[0][:, len(basis):]
    return q @ np.linalg.solve(q.T @ system @ q, q.T @ rhs)


def training(exe, jobs, protect=()):
    targets, guards = [], []
    for i, key, _, _, _, pcm in jobs:
        if i == "128" and key[0] in (0, 28) and key[1] in range(4):
            rows, _ = study.early.study(exe, pcm)
            anchor = 60 if key[0] == 0 else 61
            targets.append(rows[anchor][2:])
        elif ((i.startswith("erase/") and key % 40 == 0) or
              (i == "56" and key[0] in (0, 12, 28) and key[1] in (-1, 0))):
            rows, _ = study.early.study(exe, pcm)
            guards.extend(v[2:] for v in rows)
    if len(targets) != 8 or not guards:
        raise ValueError("Incomplete fit")
    fixed = []
    for pcm in protect:
        rows, _ = study.early.study(exe, pcm)
        guards.extend(v[2:] for v in rows)
        fixed.extend(v[2:] for v in rows[58:62])
    return solve(targets, guards, fixed)


def invoke(exe, pcm, row):
    _, proc = study.early.adapt.run(exe, pcm, "--dual-live", row, expected_model=study.early.pack.PACK)
    if (b"DUAL_LIVE" not in proc.stderr.splitlines() or
            study.early.clock.pending.identity(proc) != (study.early.pack.PACK, study.early.fit.s.t.PACK)):
        raise ValueError("Missing dual study marker or unexpected identity")
    counts, = [line.split()[1:] for line in proc.stderr.splitlines() if line.startswith(b"TEMPO_COUNTS ")]
    if list(map(int, counts)) != [(len(pcm)//2-720)//480+1]*3:
        raise ValueError("Incomplete dual projection")
    ids, ends = study.early.clock.field.observed_delivery(proc, len(pcm)//2, "block")
    return proc.stdout, list(zip(ids, ends)), study.early.trace(proc)


def independent(root):
    """Additional K2 sources, matched quiet and three speech suffixes per phase."""
    groups, pcm = study.edge.load(root / "himia-hardneg-20260928")
    edges = [study.edge.excerpts(groups[s], pcm) for s in sorted(groups)]
    del pcm
    clips = [c for c in study.edge.cross.sources(root) if c[1] == 2 and c[0] not in (56, 128)]
    if len(edges) != 15 or len(clips) != 10:
        raise ValueError("Unexpected transfer coverage")
    for i, k, phase, start, stop, quiet, speech in study.transfer.batches(clips, edges[4::4], 0):
        for j, wave in enumerate([quiet, *speech]):
            yield str(i), (phase, j-1), k, start, stop, wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "baseline", "pack", "guard"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--transfer", action="store_true", help="Evaluate only the other ten K2 sources")
    mode.add_argument("--negative", action="store_true")
    mode.add_argument("--rooms", type=Path, help="Replay the paired 1800-window room bundle")
    parser.add_argument("--room-k2-only", action="store_true")
    parser.add_argument("--packed", type=Path, help="Test the compiled protected package instead of the study")
    parser.add_argument("--verify-packed", action="store_true", help="Also compare compiled events to dual replay")
    parser.add_argument("--terminal", action="store_true", help="Require the conditional K2 event model")
    parser.add_argument("--protect-rooms", type=Path, nargs=2, metavar=("FIRST", "SECOND"),
                        help="Protect all frames of six prior K2 regressions")
    args = parser.parse_args()
    if args.terminal and (not args.packed or args.verify_packed):
        parser.error("--terminal requires --packed without unconditional dual verification")
    if args.verify_packed and not args.packed:
        parser.error("--verify-packed requires --packed")
    if args.packed and not args.protect_rooms:
        parser.error("--packed requires --protect-rooms")
    if args.room_k2_only and not args.rooms:
        parser.error("--room-k2-only requires --rooms")
    early = study.early
    early.adapt.verified(args.baseline, study.BASE)
    if args.packed:
        report_digest = sha256(args.packed.read_bytes()).hexdigest()
    early.adapt.verified(args.study, DUAL)
    guard = early.adapt.verified(args.guard, study.rows.PHASE_GUARD)
    raw = early.adapt.verified(args.pack, early.pack.PACK)
    initial = early.fit.project(raw, bytes(2256))
    jobs = [job for job in study.cases(args.root, "speech") if job[2] == 2]
    jobs.extend(study.cases(args.root, "erased"))
    if len(jobs) != 1440:
        raise ValueError("Incomplete K2 probe")
    fit_jobs = jobs
    protect = [read_clip(folder, key) for folder, keys in zip(args.protect_rooms or (), ROOM_LOSSES)
               for key in keys]
    if args.transfer:
        jobs = list(independent(args.root))
        if len(jobs) != 600:
            raise ValueError("Unexpected transfer size")
    if args.negative:
        jobs = list(study.cases(args.root, "negative"))
        if len(jobs) != 630:
            raise ValueError("Unexpected negative coverage")
    if args.rooms:
        jobs = [(name, key, k, 0, len(pcm)//2, pcm)
                for name, key, k, pcm in study.pair.cases(args.rooms)]
        if Counter(j[2] for j in jobs) != {0: 432, 1: 504, 2: 864}:
            raise ValueError("Unexpected room coverage")
        if args.room_k2_only:
            jobs = [j for j in jobs if j[2] == 2]
    report = dict(dry_run=args.dry_run, transfer=args.transfer, negative=args.negative, protected=len(protect),
                  rooms=bool(args.rooms), planned=len(jobs),
                  inputs=sha256(b"".join(sha256(job[-1]).digest() for job in jobs)).hexdigest())
    if args.packed:
        expected = TERMINAL_EVENT if args.terminal else PACKED_EVENT
        report.update(packed=report_digest, verify_packed=args.verify_packed, event_model=expected)
    if not args.dry_run:
        delta = training(args.study, fit_jobs, protect)
        row = struct.pack("<141f", *(x+y for x, y in zip(struct.unpack("<141f", initial), [*delta, 0.])))
        report["row"] = sha256(row).hexdigest()
        if args.packed and report["row"] != PACKED_ROW:
            raise ValueError("Unexpected protected primary row")

        def check(job):
            i, key, k, start, stop, pcm = job
            base, events = early.clock.audit.replay(args.baseline, study.rows.identity(study.rows.PHASE_GUARD), pcm)
            ref = base.stdout, events, early.trace(base)
            if args.packed:
                proc, observed = early.clock.audit.replay(args.packed, expected, pcm)
                trial = proc.stdout, observed, early.trace(proc)
                if args.verify_packed and invoke(args.study, pcm, guard + row) != trial:
                    raise ValueError("Compiled events differ from fitted row")
            else:
                if invoke(args.study, pcm, guard + initial) != ref:
                    raise ValueError("Unchanged projection differs")
                trial = invoke(args.study, pcm, guard + row)
            name = i
            if i == "128":
                name += "/other" if key[1] >= 4 else "/quiet" if key[1] < 0 else "/fit-speakers"
            result = "/".join(study.edge.classify(k, start, stop, v[1], v[2]) for v in (ref, trial))
            return name, result, key, ref[2], trial[2]

        totals = defaultdict(Counter)
        changes = []
        with ThreadPoolExecutor(4) as pool:
            for name, result, key, before, after in pool.map(check, jobs):
                totals[name][result] += 1
                if args.rooms and len(set(result.split("/"))) > 1:
                    changes.append([key, result, before, after])
        if args.rooms:
            report["changes"] = changes
        early.adapt.verified(args.baseline, study.BASE)
        early.adapt.verified(args.study, DUAL)
        if args.packed:
            early.adapt.verified(args.packed, report_digest)
        report.update(totals=totals)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
