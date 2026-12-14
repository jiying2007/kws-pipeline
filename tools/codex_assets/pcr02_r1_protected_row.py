"""Reproduce the noncommercial protected K1 row for a private research build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import struct
from pathlib import Path
import sys

if __package__:
    from . import pcr02_r1_early_wo as early
else:
    import pcr02_r1_early_wo as early


ROW = "4e143291e0b407372011ea398f90bf8dca8ca1d1f67f7c2d1c3dc747ec01c198"
ANCHOR = "e3ad4a6cbf892aed446b8312a2dcca1010bd5d9bb261ed3127d5425474db74d0"
STUDY = "be594ec9d2a55bcbdff2d6beebf76a39f17300e291f889a75c94dff2b7ae7a0f"
EIGHTH = "2e7cb2186837ee5b797c8696dd7b54c6c1508748179b49a2fa237ce167e42b97"
PROJECTED = "6ab089739c6a1b94b0f1092e0061ecac9c62a16cee222908dd740c688ce60368"
RESTORED = "70b268c3d0ac02585e2d97957e546df7fb18d7d58eb899ca0ef6de3309b97225"
CONSTRAINED = "49c28648eab125d50134cd2fd89b56dc552456735a6b347b5013405a163a3c23"
PHASE_FIT = "c17ddb665f4c4aa784b68d553209dd1e2f1aca0b0c0d7e0aa922a6383d2a33d5"
PHASE_GUARD = "c87cf9e7fe3313d309d355407990d68fe2356119482482aff54db9a07984d2c9"


def identity(digest):
    if digest not in (ROW, EIGHTH, PROJECTED, RESTORED, CONSTRAINED, PHASE_FIT, PHASE_GUARD):
        raise ValueError("Unexpected protected WO")
    return sha256(f"pcr02-protected-v1:{early.pack.PACK}:{early.adapt.MODEL}:{digest}".encode()).hexdigest()


EVENT = identity(ROW)


def variants(group):
    for name, digest in (("eighth", EIGHTH), ("projected", PROJECTED),
                         ("restored", RESTORED), ("constrained", CONSTRAINED),
                         ("phase-fit", PHASE_FIT), ("phase-guard", PHASE_GUARD)):
        group.add_argument("--" + name, action="store_const", dest="candidate_model",
                           const=identity(digest), help=f"Require the {name} candidate")


def interpolate(original, protected):
    if len(original) != 564 or len(protected) != 564:
        raise ValueError("Invalid WO row size")
    pairs = zip(struct.unpack("<141f", original), struct.unpack("<141f", protected))
    return struct.pack("<141f", *(x + (y - x) / 8 for x, y in pairs))


def verify(root, corpus, study, replay, row):
    event = identity(sha256(row).hexdigest())
    def check(pcm):
        expected, events, _ = early.study(study, pcm, row)
        actual, delivered = early.clock.audit.replay(replay, event, pcm)
        if (events != delivered or expected.stdout != actual.stdout or
                early.trace(expected) != early.trace(actual)):
            raise ValueError("Protected replay differs from study")
        return sha256(pcm).digest()

    binary = sha256(replay.read_bytes()).hexdigest()
    clips = early.clock.pending.development_clips(root)
    jobs = [p for _, _, _, p in early.cases(root, corpus, None)]
    jobs.extend(early.clock.joined(clips, gap)[1][0] for gap in (0, 300))
    with ThreadPoolExecutor(3) as pool:
        signatures = list(pool.map(check, jobs))
    if len(signatures) != 399 or sha256(replay.read_bytes()).hexdigest() != binary:
        raise ValueError("Incomplete run or changed replay")
    return dict(verified=len(signatures), binary=binary, inputs=sha256(b"".join(signatures)).hexdigest())


def save(path, row, *, eighth=False, projected=False, restored=False, constrained=False, phase_fit=False):
    if sum((eighth, projected, restored, constrained, phase_fit)) > 1:
        raise ValueError("Select one row")
    digest = (PHASE_FIT if phase_fit else CONSTRAINED if constrained else RESTORED if restored else
              PROJECTED if projected else EIGHTH if eighth else ROW)
    save_verified(path, row, digest)


def save_verified(path, row, digest):
    identity(digest)
    if len(row) != 564 or sha256(row).hexdigest() != digest:
        raise ValueError("Protected WO row drift")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(row)
    early.adapt.verified(path, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "anchor"):
        parser.add_argument("--"+name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-replay", type=Path, help="Compare a built host program with recomputed weights")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if sys.byteorder != "little" or (args.output and (args.output.exists() or args.output.is_symlink())):
        parser.error("Expected little-endian host and unused private output path")
    early.adapt.verified(args.study, STUDY)
    corpus = early.adapt.corpus(args.root)[0]
    guard = list(early.forecast.rooms(args.anchor))
    protect = list(early.cases(args.root, corpus, args.anchor, True))
    keys = [key for key, _, _ in guard] + [job[1] for job in protect]
    if (len(guard), len(protect)) != (48, 120) or early.clock.field.evidence_digest(sorted(keys)) != ANCHOR:
        parser.error("Unexpected anchor cohort")
    report = dict(expected=ROW, event_model=EVENT, anchor=ANCHOR, written=False)
    if not args.dry_run:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        _, row, _ = early.train(torch, args.study, args.root, corpus, guard, protect)
        early.adapt.verified(args.study, STUDY)
        if args.output:
            save(args.output, row)
            report["written"] = True
        else:
            if sha256(row).hexdigest() != ROW:
                raise ValueError("Protected WO row drift")
            report.update(verify(args.root, corpus, args.study, args.verify_replay.resolve(), row))
            early.adapt.verified(args.study, STUDY)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
