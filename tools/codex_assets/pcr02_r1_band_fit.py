"""Noncommercial CPU study: frozen V, optional pinned local research export."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess

if __package__:
    from . import pcr02_r1_adapt as adapt, pcr02_r1_band_windows as band
    from . import pcr02_r1_wu_pause as pause
else:
    import pcr02_r1_adapt as adapt, pcr02_r1_band_windows as band
    import pcr02_r1_wu_pause as pause

nb = band.nb
soak = band.soak
MODEL = "f445c5124c4704a7aa601b4d54c4eb037eb0f2a4dcddee515a2b11c6c4f36c2a"
PACK = "49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49"
HEAD = "a2fc9e28f17649f6174b94c71ca68edb2bda019032f9857d2045e6923ec539da"
COMMON = {6, 8, 32, 33, 47, 49, 54, 55, 58}
ZERO = bytes(2*141*8)
XIAO_SHA = "03d0c15fb83a077c5acff2d7d4c2c81cf24b9786cf45534a2494984685a45c20"


def export_xiao(path, data):
    if sha256(data).hexdigest() != XIAO_SHA:
        raise ValueError("Unexpected XIAO research residual")
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as out:
        out.write(data)


def scaled(delta, divisor, row="both"):
    if divisor not in (1, 2, 4, 8):
        raise ValueError("Unsupported scale")
    values = struct.pack("<282d", *(v/divisor for v in struct.unpack("<282d", delta)))
    midpoint = len(values)//2
    if row == "xiao":
        return values[:midpoint] + bytes(midpoint)
    if row == "wo":
        return bytes(midpoint) + values[midpoint:]
    if row != "both":
        raise ValueError("Unknown classifier row")
    return values


def split(train, probes):
    # One training voice. Neither Dylan nor the slow Uncle_Fu example is used.
    selected = [row for row in train if row[1] == "Vivian"]
    excluded = [i for i, (_, pcm) in enumerate(probes) if pcm in {s[3] for s in selected}]
    if ([s[0] for s in selected] != list(range(8)) or excluded != [38, 39, 40, 41]
            or COMMON.intersection(excluded)):
        raise ValueError("Training split changed")
    return selected, excluded


def external_indices(root, probes):
    outside = {(word, audio) for group, _, word, audio, _ in adapt.reviewed(root)
               if group not in ("train", "scene-derived") and word}
    selected = [i for i, pair in enumerate(probes) if pair in outside]
    if selected != list(range(38))+list(range(62, 70)):
        raise ValueError("Unexpected source groups")
    return selected


def invoke(exe, audio, mode, delta=b"", timeout=30):
    result = subprocess.run([exe, mode], input=delta+audio, capture_output=True,
                            check=True, timeout=timeout)
    if band.identity(result) != (MODEL, PACK):
        raise ValueError("Unexpected V identity")
    if mode == "--adapt" and result.stderr.splitlines().count(b"R1_STUDY_ADAPTED") != 1:
        raise ValueError("Missing adaptation marker")
    return result


def features(torch, head, study, audio, seq):
    proc = invoke(study, audio, "--features")
    rows = [list(map(float, line.split()[1:])) for line in proc.stderr.splitlines()
            if line.startswith(b"R1_STUDY ")]
    values = torch.tensor(rows, dtype=torch.float64)
    if values.shape != ((len(audio)//2-720)//480+1, 146) or not values.isfinite().all():
        raise ValueError("Invalid projection")
    x, keep = values[:, :140], values[:, 140:145]
    q, scales, bias, _ = head
    scores = (x @ q.T)*scales + bias
    scores[:, list(adapt.KEEP)] = -torch.inf
    torch.testing.assert_close(scores.amax(1), values[:, 145], atol=1e-8, rtol=0)
    # Use the selected C rows, including V's protected suffix and terminal paths.
    base = torch.cat((keep, scores.logsumexp(1, keepdim=True)), 1)
    return torch.cat((x, torch.ones_like(x[:, :1])), 1), base, seq


def train_models(torch, raw, study, ff, selected):
    head = adapt.classifier(torch, bytearray(raw))
    clean, augmented = [], []
    digest = sha256()
    for _, _, seq, pcm in selected:
        for name in ("clean", "linear", "alaw"):
            data = pcm if name == "clean" else nb.narrowband(ff, pcm, name == "linear")
            data += bytes(16000)
            digest.update(sha256(data).digest())
            row = features(torch, head, study, data, seq)
            if name == "clean":
                clean.append(row)
            augmented.append(row)
    weights, records = {"base": ZERO}, {}
    for name, samples in (("clean", clean), ("aug", augmented)):
        weights[name], records[name] = adapt.fit(torch, samples, clean)
    return weights, records, digest.hexdigest()


def observe(exe, audio, delta, target):
    proc = invoke(exe, audio, "--live-delivery" if delta is None else "--adapt", delta or b"")
    samples = len(audio)//2
    ids, ends = soak.field.observed_delivery(proc, samples, "block")
    targets = [] if target is None else [target]
    metrics = soak.score(proc, samples, targets, require_control=False)
    hits, extra = soak.callback_score(list(zip(ids, ends)), targets, samples)
    return (proc.stdout, ends, metrics["bounds_sha256"], bool(hits), len(extra),
            len(metrics["extras"]), metrics["missed"])


def compare(replay, study, weights, audio, target):
    ref = observe(replay, audio, None, target)
    rows = {name: observe(study, audio, delta, target) for name, delta in weights.items()}
    if rows["base"] != ref:
        raise ValueError("Nonzero control difference")
    return {k: v[3:] for k, v in rows.items()}


def summarize(rows, words):
    report = {}
    for name in ("base", "clean", "aug"):
        miss = [i for i, row in rows if words[i] and not row[name][0]]
        common = [i for i, row in rows if i in COMMON and words[i] and row[name][0]]
        report[name] = dict(missed=miss, common_hits=sorted(common),
            matched=[sum(words[i]==w and row[name][0] for i, row in rows) for w in (1, 2)],
            extra=[i for i, row in rows for _ in range(row[name][1])],
            peak_extra=sum(row[name][2] for _, row in rows),
            disagreement=[i for i, row in rows if words[i] and row[name][0]==bool(row[name][3])])
    return report


def long_score(study, audio, delta, targets, excluded):
    proc = invoke(study, audio, "--adapt", delta, timeout=1800)
    samples = len(audio)//2
    ids, ends = soak.field.observed_delivery(proc, samples, "block")
    row = soak.score(proc, samples, targets)
    row["delivery"] = soak.delivery_report(list(zip(ids, ends)), targets, samples)
    row["pcm"] = sha256(audio).hexdigest()
    row["heldout"] = [sum(word == k and i not in excluded and i not in row["delivery"]["missed"]
                          for i, (word, _, _) in enumerate(targets)) for k in (1, 2)]
    return row


def continuous(args, negatives, probes, weights, excluded):
    jobs = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, cases, digests in (("negative", [], band.NEGATIVE), ("mixed", probes, band.EXPECTED)):
            clean, targets = soak.assemble(negatives, cases)
            if sha256(clean).hexdigest() != nb.CLEAN[name]:
                raise ValueError("Changed development stream")
            for key in ("clean", "linear", "alaw"):
                audio = clean if key == "clean" else nb.narrowband(args.ffmpeg, clean, key == "linear")
                if key != "clean" and sha256(audio).hexdigest() != digests[key]:
                    raise ValueError("Changed development conversion")
                jobs[name+"_"+key] = pool.submit(long_score, args.study, audio, weights["aug"],
                                                  targets, excluded)
        return {k: v.result() for k, v in jobs.items()}


def near_controls(args, weights):
    jobs = [(i, phase, kind, audio)
            for (_, i, _, phase), intact, muted in pause.cases(args.root, True)
            for kind, audio in (("intact", intact), ("muted", muted))]
    if len(jobs) != 1920:
        raise ValueError("Unexpected near-word coverage")
    def evaluate(job):
        return compare(args.replay, args.study, weights, job[3], None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate, jobs))
    return {name: {f"{index}_{kind}": [phase for (i, phase, k, _), row in zip(jobs, rows)
                                      if index == i and k == kind and row[name][1]]
                   for index in (1, 5) for kind in ("intact", "muted")} for name in weights}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "ffmpeg", "replay", "study", "head"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fit-only", action="store_true")
    mode.add_argument("--export-xiao", type=Path, help="Create a new private research file for --row xiao")
    mode.add_argument("--long", action="store_true", help="Replay six continuous augmented controls")
    mode.add_argument("--near", action="store_true", help="Two near words at all 480 frame phases")
    parser.add_argument("--divisor", type=int, choices=(1, 2, 4, 8), default=1,
                        help="Divide both trained residuals before evaluation")
    parser.add_argument("--row", choices=("both", "xiao", "wo"), default="both",
                        help="Apply only the selected row after the joint fit")
    args = parser.parse_args()
    if args.export_xiao and (args.row != "xiao" or args.divisor != 1):
        parser.error("Only the unscaled --row xiao candidate is exportable")
    def hashes():
        return {k: sha256(getattr(args, k).read_bytes()).hexdigest()
                for k in ("replay", "study", "head", "ffmpeg")}
    before = hashes()
    if before["head"] != HEAD or before["replay"] == before["study"]:
        parser.error("Expected V base package and distinct programs")
    train, cases = adapt.corpus(args.root)
    probes = [(k, data) for k, data in soak.development_clips(args.root) if k]
    selected, excluded = split(train, probes)
    outside = external_indices(args.root, probes)
    report = dict(artifacts=before, excluded=excluded, training=len(selected), outside=outside)
    if args.dry_run:
        print(json.dumps(report))
        return
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights, stats, digest = train_models(torch, args.head.read_bytes(), args.study, args.ffmpeg, selected)
    weights = {name: scaled(buf, args.divisor, args.row) for name, buf in weights.items()}
    report.update(divisor=args.divisor, row=args.row,
                  evaluated={k: sha256(v).hexdigest() for k, v in weights.items()})
    report.update(training_digest=digest, fits=stats, torch=torch.__version__)
    if args.export_xiao:
        if before != hashes():
            raise ValueError("Programs changed")
        export_xiao(args.export_xiao, weights["aug"])
    elif args.near:
        report["near"] = near_controls(args, weights)
    elif not args.fit_only:
        groups, pcm = soak.load(args.root/"himia-hardneg-20260928")
        negatives = [pcm[n] for names in groups.values() for n in names]
        if args.long:
            report["streams"] = continuous(args, negatives, probes, weights, excluded)
            if before != hashes():
                raise ValueError("Programs changed")
            print(json.dumps(report, sort_keys=True))
            return
        mixed, targets = soak.assemble(negatives, probes)
        if sha256(mixed).hexdigest() != nb.CLEAN["mixed"]:
            raise ValueError("Unexpected stream")
        words = [k for k, _, _ in targets]
        def probe(i):
            word, start, end = targets[i]
            left = start//1920*1920-96000
            audio = stream[2*left:2*(end+32000)]
            return i, compare(args.replay, args.study, weights, audio, (word, start-left, end-left))
        stress = [p for label, _, p in cases if label.startswith("stress_")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for key in ("clean", "linear", "alaw"):
                def convert(p):
                    return p if key == "clean" else nb.narrowband(args.ffmpeg, p, key=="linear")
                stream = convert(mixed)
                if key != "clean" and sha256(stream).hexdigest() != band.EXPECTED[key]:
                    raise ValueError("Unexpected converted stream")
                rows = list(pool.map(probe, [i for i in range(len(targets)) if i not in excluded]))
                report[key] = summarize(rows, words)
                report[key+"_outside"] = summarize([(i, row) for i, row in rows if i in outside], words)
                def negative(i):
                    return i, compare(args.replay, args.study, weights, convert(stress[i])+bytes(16000), None)
                report[key+"_negative"] = summarize(list(pool.map(negative, range(len(stress)))), [0]*len(stress))
        raw, _ = soak.assemble(negatives, [])
        if sha256(raw).hexdigest() != nb.CLEAN["negative"]:
            raise ValueError("Changed negative input")
        left, right = 37543680, 37673360
        alaw = nb.narrowband(args.ffmpeg, raw)
        if sha256(alaw).hexdigest() != band.NEGATIVE["alaw"]:
            raise ValueError("Changed negative conversion")
        clip = alaw[2*left:2*right]
        prev = int.from_bytes(alaw[2*left-2:2*left], "little", signed=True)
        for label, audio in (("source1710", clip), ("rejected_fold1710", band.fold(clip, 32, prev, left))):
            report[label] = {k: v[1] for k, v in compare(args.replay, args.study, weights, audio, None).items()}
        if report["source1710"]["base"] or report["rejected_fold1710"]["base"] != 1:
            raise ValueError("Lost known counterexample")
    if before != hashes():
        raise ValueError("Programs changed")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
