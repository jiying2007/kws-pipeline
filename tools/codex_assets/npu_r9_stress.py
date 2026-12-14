"""Paired QDQ challenge and provenance checks for R9 students."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import npu_pair as pair, npu_ptq, npu_stress
from tools.codex_assets import npu_r7_eval as evaluation, npu_r7_review as review
from tools.codex_assets import npu_r8_consensus as vote, npu_r9_distill as kd

BUILD = ROOT/"build"


def challenge():
    import torch
    torch.set_num_threads(1)
    yield from vote.stress()
    negatives = [p for _, condition, label, p in evaluation.pair.transfer(BUILD)
                 if condition == "tail_0" and not label]
    if len(negatives) != 22 or len(set(negatives)) != 22:
        raise ValueError("unpaired transfer negatives")
    for i, pcm in enumerate(negatives):
        for name, signal in npu_stress.variants(torch, pcm, 29000+i):
            if name != "original":
                yield "neg_"+name, 0, (signal*32768).round().clamp(-32768, 32767).to(torch.int16).numpy().tobytes()


def validate_student(folder, report, held, train):
    meta = json.loads((folder/"dense/ptq.json").read_bytes())
    doc = json.loads(pair.bound(folder/"pair.json", meta["pair_sha256"]))
    recipe = doc["recipe"]
    if recipe["teachers"] != [list(x) for x in kd.TEACHERS] or meta["calibration_split"] != "train":
        raise ValueError("wrong teachers or calibration")
    for filename, field in (("ctc.pt", "checkpoint_sha256"), ("ctc.onnx", "graph_sha256")):
        pair.bound(folder/filename, doc["arms"]["ctc"][field])
    if meta["arms"]["ctc"]["sha256"] != report["model"]:
        raise ValueError("student identity mismatch")
    parents = {r[0]["file_sha256"] for r in train}
    if any(k not in parents for _, k, _ in recipe["additions"]) or any(
            k not in parents for a, b, _ in recipe["joins"] for k in (a, b)):
        raise ValueError("foreign source")
    hashes = [pair.sha(row[2]) for row in train] + [row[2] for row in recipe["additions"]+recipe["joins"]]
    if len(set(hashes)) != len(hashes) or held.intersection(hashes):
        raise ValueError("PCM leakage")


def compare_events(reference, actual):
    if [(r["pcm"], r["label"], r["name"]) for r in actual] != [
            (r["pcm"], r["label"], r["name"]) for r in reference]:
        raise ValueError("stress order drift")
    def strict(row):
        return [w for _, w in row["events"]] == [row["label"]]
    delta = dict(new_false=[], removed_false=[], lost=[], recovered=[])
    for i, (a, b) in enumerate(zip(reference, actual)):
        if a["label"] <= 0:
            if len(b["events"]) > len(a["events"]):
                delta["new_false"].append(i)
            if len(b["events"]) < len(a["events"]):
                delta["removed_false"].append(i)
        elif strict(a) != strict(b):
            delta["lost" if strict(a) else "recovered"].append(i)
    return delta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student", action="append", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    base = json.loads((vote.R7/"base.json").read_bytes())
    samples = list(challenge())
    if len(samples) != 185:
        raise ValueError("unexpected challenge size")
    held = {pair.sha(pcm) for _, _, pcm in samples}
    held.update(pair.sha(pcm) for _, _, pcm in evaluation.probes())
    groups, _ = pair.corpus(BUILD/"data-publish/kws-data-20260930")
    bridge = vote.R7/"bridge.so"
    if base["bridge"] != pair.sha(bridge.read_bytes()) or base["model"] != evaluation.pair.MODELS["1212"][0]:
        raise ValueError("baseline mismatch")
    paths = [(vote.MODELS[0], base)]
    result = dict(held_pcm=len(held), q7=review.late_blocks(BUILD/"npu-r9", "pair"), arms={})
    for folder in args.student:
        report = json.loads(folder.with_suffix(".json").read_bytes())
        validate_student(folder, report, held, groups["train"])
        paths.append((folder, report))
    if args.dry_run:
        print("verified", len(paths)-1, "students", Counter(n for n, _, _ in samples))
        return
    client = evaluation.pair.Bridge(bridge)
    features = [client.features(x) for _, _, x in samples]
    reference = None
    for folder, report in paths:
        model = pair.bound(folder/"dense/ctc.qdq.onnx", report["model"])
        runner = npu_ptq.session(model)
        rows = [dict(name=name, label=k, pcm=pair.sha(raw), events=client.events(runner, x))
                for (name, k, raw), x in zip(samples, features)]
        scores = evaluation.score(rows)
        if reference is None:
            reference = rows
        result["arms"][folder.name] = dict(model=report["model"], scores=scores, results=rows,
                                          delta=compare_events(reference, rows),
                                          reject=review.admission(base, report) if report is not base else [])
        print(folder.name, scores, flush=True)
    consensus = json.loads((vote.R8/"consensus.json").read_bytes())
    if consensus["members"][0] != base["model"] or len(consensus["members"]) != 3:
        raise ValueError("R8 identity drift")
    aux = [npu_ptq.session(pair.bound(path/"dense/ctc.qdq.onnx", digest))
           for path, digest in zip(vote.MODELS[1:], consensus["members"][1:])]
    voted = [dict(r, events=vote.combine(r["events"], *(client.events(m, x) for m in aux)))
             for r, x in zip(reference, features)]
    for i, prior in enumerate(consensus["stress"]["rows"]):
        if any(prior[k] != voted[i][k] for k in ("pcm", "name", "label", "events")):
            raise ValueError("R8 stress reference drift")
    result["vote"] = dict(members=consensus["members"], scores=evaluation.score(voted),
                          results=voted, delta=compare_events(reference, voted))
    with args.output.open("x") as out:
        json.dump(result, out, indent=2)


if __name__ == "__main__":
    main()
