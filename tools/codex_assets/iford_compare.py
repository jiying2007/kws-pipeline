"""Check matched PCR02 cascade replays and distinguish gains from regressions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.iford_capacity import summarize, delta


def check_scores(doc):
    limits = doc.get("thresholds")
    if limits is None:
        if any("confidence" in row for row in doc["rows"]):
            raise ValueError("missing thresholds")
        return None
    if len(limits) != 4 or any(type(t) is not int or not 50 <= t <= 100 for t in limits):
        raise ValueError("invalid thresholds")
    counts = [0]*4
    for row in doc["rows"]:
        if len(row["events"]) != len(row["hit_blocks"]) or len(row["events"]) != len(row["confidence"]):
            raise ValueError("score count mismatch")
        for word, block, score in zip(row["events"], row["hit_blocks"], row["confidence"]):
            if word not in (1, 2):
                raise ValueError("invalid word")
            lane = word-1 + 2*(block in row["confirm_blocks"])
            if not limits[lane]/100-1e-7 <= score <= 1:
                raise ValueError("accepted score outside threshold range")
            counts[lane] += 1
    return dict(thresholds=limits, events_by_stage_word=counts)


def comparison(paths, digest):
    report = {}
    key = None
    for path in paths:
        doc = json.loads(path.read_bytes())
        rows = doc["rows"]
        if not rows or doc["image"] != digest or path.name in report:
            raise ValueError("empty, duplicate or wrong image")
        match = (doc["first"], doc.get("first_sha256"), doc.get("student_sha256"),
                 [(r["pcm"], r["label"], r["baseline"]) for r in rows])
        if key is not None and key != match:
            raise ValueError("different first stage or unmatched input")
        key = match
        base = [dict(events=r["baseline"], label=r["label"]) for r in rows]
        metrics = dict(baseline=summarize(base), cascade=summarize(rows), delta=delta(base, rows),
                       checks=sum(len(r["calls"]) for r in rows))
        if any(doc[k] != v for k, v in metrics.items()):
            raise ValueError("inconsistent metrics")
        by_word = []
        for word in (1, 2):
            counts = {k: sum(rows[i]["label"] == word for i in metrics["delta"][k])
                      for k in ("lost", "recovered")}
            for k in ("baseline", "events"):
                counts[k+"_false"] = sum(r[k].count(word) for r in rows if r["label"] <= 0)
            by_word.append(counts)
        checks = sum(len(r["confirm_blocks"]) for r in rows)
        if checks != metrics["checks"]:
            raise ValueError("missing checks")
        confirmed = sum(b in r["confirm_blocks"] for r in rows for b in r["hit_blocks"])
        report[path.name] = dict(first=doc["first"], checks=checks, confirmed=confirmed,
                                scoring=check_scores(doc),
                                baseline=metrics["baseline"], cascade=metrics["cascade"],
                                by_word=by_word)
    return report


def compare_images(paths, digest, verifier=None, *, students=False):
    """Change only one stage at a time, keeping PCM, order and thresholds fixed."""
    if students and verifier:
        raise ValueError("do not change both stages")
    if len(paths) != 2 or paths[0].name == paths[1].name:
        raise ValueError("expected two distinct reports")
    results = {}
    docs = []
    for path, image in zip(paths, (digest, verifier or digest)):
        results.update(comparison([path], image))
        docs.append(json.loads(path.read_bytes()))
    a, b = docs
    for doc in docs:
        student = (verifier and doc["first"] == "student-QDQ") or (
            students and doc["first"] in ("student-QDQ", "student-FP32"))
        if students and not student:
            raise ValueError("expected host student")
        sha = doc.get("student_sha256" if student else "first_sha256", "")
        if ((not student and doc["first"] not in ("S02", "student-S02")) or len(sha) != 64
                or any(c not in "0123456789abcdef" for c in sha)):
            raise ValueError("expected S02 image identity")
    def identity(doc):
        return (doc["thresholds"], doc["strict"], doc["suite"], doc["cases"], doc.get("mode"),
                [(r["pcm"], r["name"], r["label"]) for r in doc["rows"]])
    if identity(a) != identity(b):
        raise ValueError("unmatched conditions")
    if verifier:
        def first(doc):
            return (doc["first"], doc.get("first_sha256"), doc.get("student_sha256"),
                    [r["baseline"] for r in doc["rows"]])
        if verifier == digest or first(a) != first(b):
            raise ValueError("different first stage or identical verifiers")
    elif students:
        if a["student_sha256"] == b["student_sha256"]:
            raise ValueError("identical students")
        if (a["library_sha256"], a["classes"]) != (b["library_sha256"], b["classes"]):
            raise ValueError("different decoder")
    elif a["first_sha256"] == b["first_sha256"]:
        raise ValueError("identical first stages")
    changes = delta(a["rows"], b["rows"])
    if a["cases"] is not None:
        indices = a["cases"]
        if len(indices) != len(a["rows"]) or len(set(indices)) != len(indices):
            raise ValueError("inconsistent case indices")
        changes = {key: [indices[i] for i in values] for key, values in changes.items()}
    report = dict(results=results, first_images=[doc.get("first_sha256") or doc.get("student_sha256")
                                                for doc in docs],
                  suite=a["suite"], cases=a["cases"], changes=changes)
    if verifier:
        report["verifiers"] = [digest, verifier]
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--compare-images", action="store_true", help="Two S02 reports, reference first")
    mode.add_argument("--compare-students", action="store_true", help="Matched FP32 or QDQ students")
    mode.add_argument("--candidate-verifier", type=Path, help="Pair with changed second-stage image only")
    p.add_argument("reports", type=Path, nargs="+")
    args = p.parse_args()
    if not args.output and not args.dry_run:
        p.error("need --output")
    digest = hashlib.sha256(args.image.read_bytes()).hexdigest()
    if args.candidate_verifier:
        report = compare_images(args.reports, digest, hashlib.sha256(args.candidate_verifier.read_bytes()).hexdigest())
    elif args.compare_images or args.compare_students:
        report = dict(image=digest, **compare_images(args.reports, digest, students=args.compare_students))
    else:
        report = dict(image=digest, results=comparison(args.reports, digest))
    print(json.dumps(report))
    if not args.dry_run:
        with args.output.open("x") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
