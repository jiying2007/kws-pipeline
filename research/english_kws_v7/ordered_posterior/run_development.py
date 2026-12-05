"""Execute a sealed, opened-development sequence experiment; never a G1 entry.

The snapshot contains metadata for grouping and exact archived frame logits.
Only posterior arrays enter the classifier. All model-selection parameters and
splits are bound before execution; original labels and full denominators stay.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import numpy as np
import scipy

from ordered_posterior import fit, predict, save_model, load_model


CLASSES = ("MERO", "MIRO", "NERO", "MEMO", "VOSEN", "BOSEN_S", "VOZEN",
           "BOSEN_Z", "HEY", "PARTIAL_M", "PARTIAL_V", "OPEN_HEY", "OPEN_PLAIN")
NAMES = CLASSES[:8]
POSTERIOR_CUT = .5
GAP_CUT = .15
SCHEMA = "kws-ordered-posterior-opened-development-v1"
VOCABULARY_SHA256 = "d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0"
PADDLE_ALIAS = "PaddleSpeech-FastSpeech2-VCTK-PWG-VCTK-ONNX-1.1"
PADDLE_ENGINE = "paddlespeech-fastspeech2-vctk-pwgan"
BASELINE_LIMIT = (
    "Accepted-name and rejection counts use the same rows and are comparable. "
    "R35 raw labels come from its family/pair readout, not a 13-class argmax; "
    "raw-label diagnostics have different definitions and are not compared. "
    "R35 was fitted on legacy909, including the held engines: the engine-held "
    "baseline is a fixed contextual reference, not an equally isolated fit."
)


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def pairs(items):
        output = {}
        for key, value in items:
            require(key not in output, "duplicate JSON key")
            output[key] = value
        return output
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def sample_weights(rows, indices):
    """Equal class mass, then equal canonical parent mass within each class."""
    selected = [rows[i] for i in indices]
    counts = Counter((r["label"], r["parent"]) for r in selected)
    parents = {c: {r["parent"] for r in selected if r["label"] == c} for c in CLASSES}
    require(all(parents.values()), "each training split requires all 13 classes")
    result = np.array([1. / (len(CLASSES) * len(parents[r["label"]]) *
                              counts[r["label"], r["parent"]]) for r in selected])
    require(np.isclose(result.sum(), 1., atol=1e-12, rtol=0), "balanced weights sum")
    return result


def decisions(probabilities):
    """Fixed discriminant cuts; scores are not calibrated event probabilities."""
    p = np.asarray(probabilities, dtype=np.float64)
    require(p.ndim == 2 and p.shape[1] == len(CLASSES) and np.isfinite(p).all(), "posterior geometry")
    require(np.all(p >= 0) and np.allclose(p.sum(axis=1), 1., atol=1e-10, rtol=0), "posterior simplex")
    output = []
    for row in p:
        best = int(np.argmax(row))
        second = float(np.max(np.delete(row, best)))
        gap = float(row[best] - second)
        accepted = best < 8 and float(row[best]) >= POSTERIOR_CUT and gap > GAP_CUT
        output.append({"raw": CLASSES[best], "prediction": CLASSES[best] if accepted else "OTHER",
                       "normalized_discriminant": float(row[best]), "gap": gap})
    return output


def metrics(rows, outputs, *, raw_definition="class_argmax"):
    require(len(rows) == len(outputs) and len(rows) > 0, "complete metric denominator")
    require(raw_definition in ("class_argmax", "r35_family_readout"), "raw-label definition")
    require(all(r["label"] in CLASSES for r in rows), "metric labels")
    require(all(o["prediction"] in NAMES + ("OTHER",) for o in outputs), "metric acceptance labels")
    def one(rr, oo):
        named = sum(r["label"] in NAMES for r in rr)
        own = {c: sum(r["label"] == c and o["prediction"] == c for r, o in zip(rr, oo)) for c in NAMES}
        den = {c: sum(r["label"] == c for r in rr) for c in NAMES}
        result = {"rows": len(rr), "named_rows": named, "own_supported": own,
                "own_denominators": den, "own_total": sum(own.values()),
                "named_rejected": sum(r["label"] in NAMES and o["prediction"] == "OTHER" for r, o in zip(rr, oo)),
                "controls": len(rr) - named,
                "controls_rejected": sum(r["label"] not in NAMES and o["prediction"] == "OTHER" for r, o in zip(rr, oo)),
                "wrong_named_acceptances": sum(o["prediction"] in NAMES and o["prediction"] != r["label"] for r, o in zip(rr, oo)),
                "target_false_accepts": {c: sum(o["prediction"] == c and r["label"] != c for r, o in zip(rr, oo)) for c in ("MERO", "VOSEN")},
                "target_non_target_denominators": {c: sum(r["label"] != c for r in rr) for c in ("MERO", "VOSEN")},
                "raw_definition": raw_definition}
        raw_named = sum(r["label"] in NAMES and o.get("raw") == r["label"] for r, o in zip(rr, oo))
        raw_all = sum(o.get("raw") == r["label"] for r, o in zip(rr, oo))
        if raw_definition == "class_argmax":
            result.update(raw_named_top1_correct=raw_named, raw_13_class_correct=raw_all)
        else:
            result.update(raw_family_readout_named_matches=raw_named,
                          raw_family_readout_label_matches=raw_all)
        return result
    output = one(rows, outputs)
    for key in ("engine", "parent"):
        output["by_" + key] = {}
        for group in sorted({r[key] for r in rows}):
            indices = [i for i, r in enumerate(rows) if r[key] == group]
            output["by_" + key][group] = one([rows[i] for i in indices], [outputs[i] for i in indices])
    return output


def verify_splits(rows, splits):
    """Bind the whole declared cohorts, not merely nine nonoverlapping lists."""
    require(len(rows) == 1125, "complete development snapshot")
    require(type(splits) is list and len(splits) == 9, "nine complete split objects")
    for split in splits:
        require(type(split) is dict and set(split) == {"name", "kind", "train", "test"}, "exact split fields")
        require(type(split["train"]) is list and type(split["test"]) is list and
                all(type(i) is int for i in split["train"] + split["test"]), "exact integer split indices")
    require([r["cohort"] for r in rows] == ["legacy"] * 909 +
            ["opened144"] * 144 + ["r40_report_only"] * 72, "exact cohort order")
    legacy_parents = {r["parent"] for r in rows[:909]}
    parents = sorted({r["parent"] for r in rows[909:1053]})
    r40_parents = {r["parent"] for r in rows[1053:]}
    require(len(legacy_parents) == 54 and len(parents) == 6 and len(r40_parents) == 6,
            "canonical parent counts")
    require(legacy_parents.isdisjoint(parents) and
            (legacy_parents | set(parents)).isdisjoint(r40_parents), "whole-parent cohort exclusion")
    for row in rows:
        canonical = PADDLE_ENGINE if row["original_engine"] == PADDLE_ALIAS else row["original_engine"]
        require(row["engine"] == canonical, "canonical engine alias")
    expected = []
    for index, parent in enumerate(parents, 1):
        train = [i for i in range(1053) if rows[i]["parent"] != parent]
        test = [i for i in range(909, 1053) if rows[i]["parent"] == parent]
        require((len(train), len(test)) == (1029, 24), "whole-person fold denominator")
        require(Counter(rows[i]["engine"] for i in test) ==
                {"coqui-fastpitch-vctk-hifigan-v2": 12, PADDLE_ENGINE: 12}, "both engines held with person")
        expected.append(dict(name=f"person-{index:02d}", kind="parent", train=train, test=test))
    for alias, engine, size in (("fastpitch", "coqui-fastpitch-vctk-hifigan-v2", 537),
                                ("paddle", PADDLE_ENGINE, 725)):
        test = [i for i in range(909, 1053) if rows[i]["engine"] == engine]
        blocked = {rows[i]["parent"] for i in test}
        train = [i for i in range(1053) if rows[i]["engine"] != engine and rows[i]["parent"] not in blocked]
        require((len(train), len(test), len(blocked)) == (size, 72, 6), "engine/person fold denominator")
        expected.append(dict(name="engine-" + alias, kind="engine_and_parent", train=train, test=test))
    expected.append(dict(name="full1053-r40", kind="opened_report_only",
                         train=list(range(1053)), test=list(range(1053, 1125))))
    require(splits == expected, "exact six parent, two engine/person and one full fit splits")
    for split in splits:
        train, test = split["train"], split["test"]
        require({rows[i]["parent"] for i in train}.isdisjoint(rows[i]["parent"] for i in test), "train/test parent overlap")
        require({rows[i]["pcm_sha256"] for i in train}.isdisjoint(rows[i]["pcm_sha256"] for i in test), "train/test PCM overlap")
        sample_weights(rows, train)


def development_checks(candidate, baseline):
    """Predeclared opened144 progress only; no formal admission or promotion."""
    require(candidate["rows"] == baseline["rows"] == 144 and
            candidate["own_denominators"] == baseline["own_denominators"] == dict.fromkeys(NAMES, 12),
            "primary complete named denominators")
    require(len(candidate["by_engine"]) == 2 and
            all(part["own_denominators"] == dict.fromkeys(NAMES, 6)
                for part in candidate["by_engine"].values()), "primary complete engine denominators")
    return {
        "each_name_at_least_10_of_12": all(candidate["own_supported"][n] >= 10 for n in NAMES),
        "each_engine_name_at_least_4_of_6": all(part["own_supported"][n] >= 4
            for part in candidate["by_engine"].values() for n in NAMES),
        "own_support_each_nondecreasing": all(candidate["own_supported"][n] >= baseline["own_supported"][n] for n in NAMES),
        "controls_nondecreasing": candidate["controls_rejected"] >= baseline["controls_rejected"],
        "wrong_names_decrease": candidate["wrong_named_acceptances"] < baseline["wrong_named_acceptances"],
        "zero_target_false_accepts": candidate["target_false_accepts"] == {"MERO": 0, "VOSEN": 0},
    }


def model_binding(plan, plan_sha):
    return {"plan_sha256": plan_sha, "snapshot_sha256": plan["snapshot"]["sha256"],
            "class_order": list(CLASSES), "cuts": plan["cuts"],
            "input_vocabulary_sha256": plan["feature_contract"]["vocabulary_sha256"],
            "runtime_scope": "Host sequence readout over frozen Wav2Vec2 phoneme logits; not a standalone KWS or SSC305 model."}


def load_inputs(plan, plan_path):
    root = plan_path.parent
    snapshot_path = (root / plan["snapshot"]["path"]).resolve()
    require(digest(snapshot_path) == plan["snapshot"]["sha256"], "snapshot bytes changed")
    snapshot = read(snapshot_path)
    rows = snapshot["rows"]
    require(snapshot["schema"] == "kws-opened-frame-snapshot-v1", "snapshot schema")
    require(len(rows) == 1125 and len({r["id"] for r in rows}) == 1125, "complete 1053 plus R40 CAL72")
    require(Counter(r["cohort"] for r in rows) == {"legacy": 909, "opened144": 144, "r40_report_only": 72}, "cohort counts")
    require(all(r["access_scope"] == "opened_development" and r["label"] in CLASSES for r in rows), "opened-only input")
    verify_splits(rows, plan["splits"])
    arrays = []
    for row in rows:
        pin = row["logits"]
        raw_path = snapshot_path.parent / pin["path"]
        require(not raw_path.is_symlink(), "source logit cannot be a symlink")
        path = raw_path.resolve()
        require(path.is_file() and path.stat().st_size == pin["bytes"]
                and digest(path) == pin["sha256"], "original logit binding")
        logits = np.fromfile(path, dtype="<f4").reshape(-1, 392).astype(np.float64)
        require(logits.shape[0] == row["frames"] and logits.shape[0] >= 5 and np.isfinite(logits).all(), "original frame geometry")
        logits -= logits.max(axis=1, keepdims=True)
        q = np.exp(logits)
        q /= q.sum(axis=1, keepdims=True)
        arrays.append(q)
    return rows, arrays


def predict_values(model, arrays):
    result = predict(model, arrays)
    return np.asarray(result["probabilities"]), np.asarray(result["scores"])


def verify_plan(plan_path, expected):
    require(digest(plan_path) == expected, "sealed plan hash mismatch")
    plan = read(plan_path)
    require(plan["schema"] == SCHEMA and plan["formal_G1"] is False and plan["product_qualification"] is False, "development scope")
    require(plan["classes"] == list(CLASSES) and plan["cuts"] == {"posterior_at_least": POSTERIOR_CUT, "gap_strictly_above": GAP_CUT}, "fixed decision")
    require(plan["feature_contract"]["vocabulary_sha256"] == VOCABULARY_SHA256, "exact native phoneme vocabulary")
    require(plan["fits"] == len(plan["splits"]) == 9, "exact nine fits")
    require(type(plan["maximum_seconds"]) is int and plan["maximum_seconds"] > 0, "positive total time budget")
    require(plan["runtime"] == {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__}, "runtime version")
    require(all(os.environ.get(k) == v for k, v in plan["environment"].items()), "thread/offline environment")
    require(len(plan["code"]) == 2 and {entry["name"] for entry in plan["code"]} ==
            {"ordered_posterior.py", "run_development.py"}, "complete executable source pins")
    for entry in plan["code"]:
        require(digest(Path(__file__).parent / entry["name"]) == entry["sha256"], "sealed executable source")
    return plan


def cold(plan, plan_path, output):
    require(not (output / "FAILED.json").exists(), "failed execution cannot pass cold completion")
    started = read(output / "STARTED.json")
    complete = read(output / "COMPLETED.json")
    require(started["plan_sha256"] == digest(plan_path) and started["planned_fits"] == 9 and
            complete["actual_fits"] == 9, "complete execution bound to this plan")
    require(started["pid"] != os.getpid(), "cold replay requires a fresh process")
    rows, arrays = load_inputs(plan, plan_path)
    reports, oof = [], {}
    for split in plan["splits"]:
        folder = output / split["name"]
        report = read(folder / "RETURNED.json")
        require(report["split"] == split["name"] and report["kind"] == split["kind"], "exact returned split")
        require(report["model_binding"] == model_binding(plan, digest(plan_path)), "checkpoint input and decision binding")
        require(digest(folder / "model.npz") == report["model_sha256"], "checkpoint identity")
        for filename, key in (("PREDICTIONS.npz", "predictions_sha256"),
                              ("FIT_RETURNED.json", "fit_return_sha256"),
                              ("TRAIN_WEIGHTS.npz", "train_weights_sha256"),
                              ("ROW_RESULTS.json", "row_results_sha256")):
            require(digest(folder / filename) == report[key], "saved first-return identity: " + filename)
        model = load_model(folder / "model.npz")
        p, s = predict_values(model, [arrays[i] for i in split["test"]])
        with np.load(folder / "PREDICTIONS.npz", allow_pickle=False) as prior:
            require(prior["indices"].tolist() == split["test"] and
                    p.shape == prior["probabilities"].shape == s.shape == prior["scores"].shape ==
                    (len(split["test"]), len(CLASSES)), "cold exact rows and score geometry")
            pe = float(np.max(np.abs(p - prior["probabilities"])))
            se = float(np.max(np.abs(s - prior["scores"])))
            same = [(r["raw"], r["prediction"]) for r in decisions(p)] == [
                (r["raw"], r["prediction"]) for r in decisions(prior["probabilities"])]
        require(pe <= 1e-10 and se <= 1e-10 and same, "cold replay tolerance")
        actual = decisions(p)
        selected = [rows[i] for i in split["test"]]
        require(metrics(selected, actual) == report["candidate"], "cold complete candidate counts")
        require(metrics(selected, [r["baseline"] for r in selected], raw_definition="r35_family_readout") ==
                report["baseline"], "cold baseline counts and definition")
        if split["kind"] == "parent":
            for i, value in zip(split["test"], actual):
                require(i not in oof, "cold duplicate OOF return")
                oof[i] = value
        reports.append({"split": split["name"], "rows": len(split["test"]), "max_probability_error": pe,
                        "max_score_error": se, "decisions_equal": same})
    require(sorted(oof) == list(range(909, 1053)), "cold complete OOF coverage")
    primary = rows[909:1053]
    candidate = metrics(primary, [oof[i] for i in range(909, 1053)])
    baseline = metrics(primary, [r["baseline"] for r in primary], raw_definition="r35_family_readout")
    checks = development_checks(candidate, baseline)
    require(complete["oof144_candidate"] == candidate and complete["oof144_baseline"] == baseline and
            complete["development_checks"] == checks and complete["development_progress"] == all(checks.values()),
            "cold original aggregate and development decision")
    write(output / "COLD_REPLAY.json", {"created_at": now(), "pid": os.getpid(), "fits": 0, "reports": reports, "passed": True})


def execute(plan, plan_path, output, plan_sha):
    output.mkdir(mode=0o700)
    start = time.monotonic()
    write(output / "STARTED.json", {"created_at": now(), "pid": os.getpid(), "plan_sha256": plan_sha, "planned_fits": 9})
    try:
        rows, arrays = load_inputs(plan, plan_path)
        labels = np.array([CLASSES.index(r["label"]) for r in rows], dtype=int)
        reports, all_oof = [], {}
        for split in plan["splits"]:
            folder = output / split["name"]
            folder.mkdir()
            train, test = split["train"], split["test"]
            weights = sample_weights(rows, train)
            write(folder / "STARTED.json", {"created_at": now(), "train_rows": len(train), "test_rows": len(test),
                                           "kind": split["kind"], "fit_attempt": 1})
            np.savez(folder / "TRAIN_WEIGHTS.npz", indices=np.array(train), weights=weights)
            result = fit([arrays[i] for i in train], labels[train], weights,
                         class_count=13, state_count=5, batch_size=32)
            write(folder / "FIT_RETURNED.json", result.report)
            require(result.model is not None, "numeric fitting failure; final state preserved")
            save_model(result.model, folder / "model.npz")
            p, s = predict_values(result.model, [arrays[i] for i in test])
            np.savez(folder / "PREDICTIONS.npz", indices=np.array(test), probabilities=p, scores=s)
            actual = decisions(p)
            selected = [rows[i] for i in test]
            baseline = [r["baseline"] for r in selected]
            counts = metrics(selected, actual)
            base = metrics(selected, baseline, raw_definition="r35_family_readout")
            write(folder / "ROW_RESULTS.json", [dict(id=r["id"], truth=r["label"], parent=r["parent"],
                                                     engine=r["engine"], candidate=o, baseline=b)
                                                  for r, o, b in zip(selected, actual, baseline)])
            report = {"split": split["name"], "kind": split["kind"], "fit": result.report,
                      "candidate": counts, "baseline": base, "model_sha256": digest(folder / "model.npz"),
                      "model_binding": model_binding(plan, plan_sha),
                      "predictions_sha256": digest(folder / "PREDICTIONS.npz"),
                      "fit_return_sha256": digest(folder / "FIT_RETURNED.json"),
                      "train_weights_sha256": digest(folder / "TRAIN_WEIGHTS.npz"),
                      "row_results_sha256": digest(folder / "ROW_RESULTS.json"),
                      "baseline_comparison_limit": BASELINE_LIMIT,
                      "training_parent_count": len({rows[i]["parent"] for i in train}),
                      "test_parent_count": len({rows[i]["parent"] for i in test}),
                      "parent_overlap": 0, "new_neural_encoder_calls": 0, "formal_G1": False,
                      "product_qualification": False, "created_at": now()}
            write(folder / "RETURNED.json", report)
            reports.append(report)
            if split["kind"] == "parent":
                for i, value in zip(test, actual):
                    require(i not in all_oof, "duplicate OOF return")
                    all_oof[i] = value
            print(json.dumps({"event": "fit_returned", "split": split["name"], "own": counts["own_total"],
                              "named": counts["named_rows"], "wrong": counts["wrong_named_acceptances"],
                              "controls_rejected": counts["controls_rejected"]}), flush=True)
        require(sorted(all_oof) == list(range(909, 1053)), "complete 144-row OOF")
        rr = rows[909:1053]
        candidate = metrics(rr, [all_oof[i] for i in range(909, 1053)])
        baseline = metrics(rr, [r["baseline"] for r in rr], raw_definition="r35_family_readout")
        checks = development_checks(candidate, baseline)
        write(output / "COMPLETED.json", {"created_at": now(), "actual_fits": len(reports), "seconds": time.monotonic() - start,
              "oof144_candidate": candidate, "oof144_baseline": baseline, "development_checks": checks,
              "development_progress": all(checks.values()), "automatic_promotion": False, "formal_G1": False,
              "development_progress_scope": "Opened144 head-development progress only; not G1, training admission or deployment acceptance.",
              "baseline_comparison_limit": BASELINE_LIMIT,
              "product_qualification": False, "new_TTS_ASR_or_encoder_calls": 0,
              "fits": [{k: r[k] for k in ("split", "kind", "model_sha256", "fit")} for r in reports]})
    except BaseException as error:
        write(output / "FAILED.json", {"created_at": now(), "type": type(error).__name__, "error": str(error),
              "traceback": traceback.format_exc(), "seconds": time.monotonic() - start,
              "completed_fit_returns": len(list(output.glob("*/FIT_RETURNED.json"))), "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "execute", "cold"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = verify_plan(args.plan, args.plan_sha256)
    if args.mode == "verify":
        rows, arrays = load_inputs(plan, args.plan)
        print(json.dumps({"status": "verified", "rows": len(rows), "frames": sum(len(x) for x in arrays), "fits": 0}))
    elif args.mode == "cold":
        cold(plan, args.plan, args.output)
    else:
        def timed_out(*_):
            raise TimeoutError("predeclared total execution time exceeded")
        signal.signal(signal.SIGALRM, timed_out)
        signal.alarm(plan["maximum_seconds"])
        execute(plan, args.plan, args.output, args.plan_sha256)


if __name__ == "__main__":
    main()
