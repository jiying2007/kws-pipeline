"""Bounded optimization audit orchestration; no held-out model selection.

Workers only fit the original training-only objective. Evaluation is delayed
until all nine planned workers have returned successfully. The first study is
immutable. This experiment is opened development, never product qualification.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

PROCESS_INSTANCE = uuid.uuid4().hex
SCHEMA = "kws-ordered-posterior-optimization-audit-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def pairs(items):
        out = {}
        for k, v in items:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def now():
    return datetime.now(timezone.utc).isoformat()


def pin(root, entry):
    p = root / entry["path"]
    require(not p.is_symlink() and p.is_file() and digest(p) == entry["sha256"], "pinned original file")
    return p.resolve()


def context(plan_path, expected):
    require(digest(plan_path) == expected, "sealed audit plan")
    plan = read(plan_path)
    require(plan["schema"] == SCHEMA and plan["fits"] == 9 and
            plan["formal_G1"] is False and plan["product_qualification"] is False,
            "exact audit scope")
    require(plan["parallel_workers"] == 3 and plan["maximum_seconds"] == 5400,
            "fixed resource plan")
    root = plan_path.parent
    require({p["name"] for p in plan["code"]} ==
            {"optimization_audit.py", "run_optimization_audit.py"} and len(plan["code"]) == 2,
            "complete audit source")
    source = {p["name"]: pin(root, p) for p in plan["code"]}
    require(source[Path(__file__).name] == Path(__file__).resolve(), "executed orchestrator identity")
    base_sources = {p["name"]: pin(root, p) for p in plan["base_code"]}
    require(set(base_sources) == {"ordered_posterior.py", "run_development.py"} and
            len(plan["base_code"]) == 2 and
            len({p.parent for p in base_sources.values()}) == 1, "exact frozen base source")
    sys.path.insert(0, str(base_sources["run_development.py"].parent))
    base = importlib.import_module("run_development")
    require(Path(base.__file__).resolve() == base_sources["run_development.py"], "loaded frozen base module")
    base_plan_path = pin(root, plan["base_plan"])
    original = base.verify_plan(base_plan_path, plan["base_plan"]["sha256"])
    require(plan["runtime"] == original["runtime"] and plan["environment"] == original["environment"],
            "unchanged runtime environment")
    require([m["split"] for m in plan["source_models"]] == [s["name"] for s in original["splits"]],
            "complete nine original starting models")
    for row in plan["source_models"]:
        for name in ("model", "fit_return", "train_weights"):
            pin(root, row[name])
    required_returns = ["COMPLETED.json", "COLD_REPLAY.json"] + [s["name"] + "/RETURNED.json" for s in original["splits"]]
    require([p["name"] for p in plan["base_returns"]] == required_returns, "all frozen base returns")
    originals = {p["name"]: read(pin(root, p)) for p in plan["base_returns"]}
    require(originals["COMPLETED.json"]["actual_fits"] == 9 and
            originals["COLD_REPLAY.json"]["passed"] is True, "completed reproducible original study")
    require([f["split"] for f in originals["COMPLETED.json"]["fits"]] ==
            [s["name"] for s in original["splits"]], "complete ordered original fit list")
    for model_pin, split, original_fit in zip(plan["source_models"], original["splits"],
                                             originals["COMPLETED.json"]["fits"]):
        returned = originals[split["name"] + "/RETURNED.json"]
        require(returned["split"] == split["name"] and returned["kind"] == split["kind"] and
                returned["model_binding"] == base.model_binding(original, plan["base_plan"]["sha256"]),
                "original model input and decision contract")
        for field, returned_key in (("model", "model_sha256"), ("fit_return", "fit_return_sha256"),
                                    ("train_weights", "train_weights_sha256")):
            require(model_pin[field]["sha256"] == returned[returned_key], "original starting artifact identity")
        require(original_fit["model_sha256"] == returned["model_sha256"] and
                original_fit["fit"] == returned["fit"], "original completed fit binding")
    require(all(not x["fit"]["converged"] for x in originals["COMPLETED.json"]["fits"]),
            "optimization audit follows original nonconvergence")
    return plan, original, base, base_plan_path, source, originals


def model_binding(plan, original, base, audit_sha):
    value = base.model_binding(original, plan["base_plan"]["sha256"])
    value["base_plan_sha256"] = plan["base_plan"]["sha256"]
    value["audit_plan_sha256"] = audit_sha
    return value


def verify_worker(folder, split, plan, original, base, audit_sha, plan_root):
    import math
    import numpy as np
    worker = read(folder / "RETURNED.json")
    initial = next(x for x in plan["source_models"] if x["split"] == split["name"])
    require(worker["split"] == split["name"] and worker["kind"] == split["kind"] and
            worker["plan_sha256"] == audit_sha and
            worker["model_binding"] == model_binding(plan, original, base, audit_sha),
            "complete worker model binding")
    for field, key in (("model", "source_model_sha256"), ("fit_return", "source_fit_return_sha256"),
                       ("train_weights", "source_train_weights_sha256")):
        require(worker[key] == initial[field]["sha256"], "worker original artifact identity")
    filenames = {"INITIAL_RETURN.npz", "TERMINAL_RETURN.npz", "EVALUATIONS.jsonl",
                 "ACCEPTED_ITERATES.jsonl", "FIT_RETURNED.json", "model.npz"}
    require(set(worker["artifacts"]) == filenames, "complete worker artifacts")
    for filename in filenames:
        require(digest(folder / filename) == worker["artifacts"][filename], "worker artifact changed")
    fit = read(folder / "FIT_RETURNED.json")
    require(fit == worker["fit"] and fit["method"] == plan["method"] and
            fit["numerical_failure"] is None and fit["optimizer_failure"] is None and
            fit["status"] in (0,1) and fit["optimizer_success"] == (fit["status"] == 0),
            "valid final worker fit")
    require(0 <= fit["nit"] <= 1000 and 1 <= fit["nfev"] <= 1500 and
            fit["completed_function_evaluations"] == fit["nfev"] and
            fit["heldout_rows_predicted"] == worker["head_predictions"] == 0 and
            worker["new_fit_attempts"] == 1, "actual worker budgets and no held-out predictions")
    evaluations = [json.loads(s) for s in (folder / "EVALUATIONS.jsonl").read_text().splitlines()]
    accepted = [json.loads(s) for s in (folder / "ACCEPTED_ITERATES.jsonl").read_text().splitlines()]
    require(len(evaluations) == fit["nfev"] and len(accepted) == fit["nit"] + 1 and
            [x["nfev"] for x in evaluations] == list(range(1,fit["nfev"]+1)) and
            [x["nit"] for x in accepted] == list(range(fit["nit"]+1)), "complete optimization trace")
    keys = ("objective", "gradient_l2_norm", "gradient_infinity_norm", "parameters_sha256", "gradient_sha256")
    for a in accepted:
        require(1 <= a["nfev"] <= len(evaluations) and
                all(a[k] == evaluations[a["nfev"]-1][k] for k in keys), "accepted iterate first return")
    require(all(fit["initial_return"][k] == accepted[0][k] and
                fit["terminal_return"][k] == accepted[-1][k] for k in keys), "initial/final trace binding")
    def array_sha(a):
        return hashlib.sha256(np.asarray(a,dtype="<f8").tobytes(order="C")).hexdigest()
    for filename, summary in (("INITIAL_RETURN.npz",fit["initial_return"]),
                              ("TERMINAL_RETURN.npz",fit["terminal_return"])):
        with np.load(folder / filename,allow_pickle=False) as raw:
            x, g, f = raw["parameters"],raw["gradient"],float(raw["objective"])
            require(x.shape == g.shape == (13*5*392,) and np.isfinite(x).all() and
                    np.isfinite(g).all() and math.isfinite(f), "raw optimization return geometry")
            require(array_sha(x) == summary["parameters_sha256"] and
                    array_sha(g) == summary["gradient_sha256"] and f == summary["objective"] and
                    float(np.linalg.norm(g)) == summary["gradient_l2_norm"] and
                    float(np.max(np.abs(g))) == summary["gradient_infinity_norm"], "raw return identity")
            if filename == "INITIAL_RETURN.npz":
                declared = base.load_model(pin(plan_root,initial["model"]))
                require(np.array_equal(x,declared.weights.ravel()), "exact saved initialization weights")
            if filename == "TERMINAL_RETURN.npz":
                weights = x.reshape(13,5,392)
                centered = weights-weights.mean(axis=-1,keepdims=True)
                require(np.array_equal(base.load_model(folder/"model.npz").weights,centered),
                        "saved model matches final accepted weights")
    require(all(fit[k] == fit["terminal_return"][k] for k in
                ("objective","gradient_l2_norm","gradient_infinity_norm")) and
            fit["objective_decrease"] == fit["initial_return"]["objective"]-fit["terminal_return"]["objective"],
            "fit summary matches raw first and final returns")
    require(fit["stationary"] == (fit["gradient_infinity_norm"] <= 1e-5), "truthful stationarity")
    return worker


def evaluate(plan, original, base, base_plan_path, output, audit_sha, plan_root):
    import numpy as np
    workers = {split["name"]:verify_worker(output/split["name"],split,plan,original,base,audit_sha,plan_root)
               for split in original["splits"]}
    rows, arrays = base.load_inputs(original, base_plan_path)
    all_oof, summaries = {}, []
    for split in original["splits"]:
        folder = output / split["name"]
        worker = workers[split["name"]]
        require(not (folder / "FAILED.json").exists(), "failed worker cannot be evaluated")
        require(worker["model_binding"] == model_binding(plan, original, base, audit_sha),
                "worker input and decision contract")
        model_path = folder / "model.npz"
        model = base.load_model(model_path)
        p, s = base.predict_values(model, [arrays[i] for i in split["test"]])
        np.savez(folder / "PREDICTIONS.npz", indices=np.array(split["test"]), probabilities=p, scores=s)
        chosen = base.decisions(p)
        selected = [rows[i] for i in split["test"]]
        baseline = [row["baseline"] for row in selected]
        row_results = [dict(id=r["id"], truth=r["label"], parent=r["parent"], engine=r["engine"],
                            candidate=c, baseline=b) for r, c, b in zip(selected, chosen, baseline)]
        write(folder / "ROW_RESULTS.json", row_results)
        report = dict(split=split["name"], kind=split["kind"],
                      audit_plan_sha256=audit_sha, base_plan_sha256=plan["base_plan"]["sha256"],
                      model_binding=model_binding(plan, original, base, audit_sha),
                      model_sha256=digest(model_path), worker_return_sha256=digest(folder / "RETURNED.json"),
                      fit_return_sha256=digest(folder / "FIT_RETURNED.json"),
                      predictions_sha256=digest(folder / "PREDICTIONS.npz"),
                      row_results_sha256=digest(folder / "ROW_RESULTS.json"),
                      candidate=base.metrics(selected, chosen),
                      baseline=base.metrics(selected, baseline, raw_definition="r35_family_readout"),
                      fit=read(folder / "FIT_RETURNED.json"),
                      parent_overlap=0, new_TTS_ASR_or_encoder_calls=0,
                      formal_G1=False, product_qualification=False, created_at=now())
        write(folder / "EVALUATION_RETURNED.json", report)
        summaries.append(report)
        if split["kind"] == "parent":
            for i, value in zip(split["test"], chosen):
                require(i not in all_oof, "duplicate OOF output")
                all_oof[i] = value
    require(sorted(all_oof) == list(range(909, 1053)), "complete OOF144")
    primary = rows[909:1053]
    current = base.metrics(primary, [all_oof[i] for i in range(909, 1053)])
    reference = base.metrics(primary, [r["baseline"] for r in primary], raw_definition="r35_family_readout")
    checks = base.development_checks(current, reference)
    return summaries, current, reference, checks


def execute(plan_path, expected, output):
    plan, original, base, base_plan_path, source, originals = context(plan_path, expected)
    output.mkdir(mode=0o700)
    start = time.monotonic()
    active, handles, attempted, returned = {}, {}, [], []
    write(output / "STARTED.json", dict(created_at=now(), pid=os.getpid(), process_instance=PROCESS_INSTANCE,
          plan_sha256=expected, planned_new_fits=9, maximum_workers=3,
          initialization="saved v1 weights; fresh L-BFGS state", first_study_unchanged=True))
    def launch(split):
        name = split["name"]
        out = (output / (name + ".stdout.txt")).open("xb")
        err = (output / (name + ".stderr.txt")).open("xb")
        command = [sys.executable, str(source["optimization_audit.py"]), "--plan", str(plan_path),
                   "--plan-sha256", expected, "--split", name, "--output", str(output / name)]
        child = subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True)
        active[name] = child
        handles[name] = (out, err)
        attempted.append(name)
        print(json.dumps(dict(event="worker_started", split=name, pid=child.pid)), flush=True)
    try:
        queue = iter(original["splits"])
        exhausted = False
        while active or not exhausted:
            require(time.monotonic() - start < plan["maximum_seconds"], "predeclared total audit timeout")
            finished = []
            for name, child in active.items():
                code = child.poll()
                if code is not None:
                    for stream in handles.pop(name):
                        stream.close()
                    require(code == 0 and not (output / name / "FAILED.json").exists(),
                            "worker technical failure: " + name + " exit=" + str(code))
                    require((output / name / "model.npz").is_file() and (output / name / "RETURNED.json").is_file(),
                            "complete worker artifacts")
                    returned.append(name)
                    finished.append(name)
                    print(json.dumps(dict(event="worker_returned", split=name)), flush=True)
            for name in finished:
                del active[name]
            while len(active) < plan["parallel_workers"] and not exhausted:
                split = next(queue, None)
                if split is None:
                    exhausted = True
                else:
                    launch(split)
            if active:
                time.sleep(.25)
        require(len(returned) == 9, "all nine fits before any held-out evaluation")
        summaries, current, reference, checks = evaluate(plan, original, base, base_plan_path, output, expected,plan_path.parent)
        write(output / "COMPLETED.json", dict(created_at=now(), actual_new_fits=9,
              actual_evaluation_rows=sum(len(s["test"]) for s in original["splits"]),
              seconds=time.monotonic()-start, maximum_workers=3,
              original_fit_count=9, original_nonconverged_count=9,
              oof144_candidate=current, oof144_baseline=reference,
              oof144_initial_candidate=originals["COMPLETED.json"]["oof144_candidate"],
              development_checks=checks, development_progress=all(checks.values()),
              fits=[dict(split=r["split"], kind=r["kind"], model_sha256=r["model_sha256"], fit=r["fit"]) for r in summaries],
              initial_optimizer_history_restored=False, heldout_checkpoint_selection=False,
              automatic_promotion=False, formal_G1=False, product_qualification=False,
              baseline_comparison_limit=base.BASELINE_LIMIT, new_TTS_ASR_or_encoder_calls=0))
    except BaseException as exc:
        for name, child in active.items():
            if child.poll() is None:
                child.terminate()
        for name, child in active.items():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for out, err in handles.values():
            out.close()
            err.close()
        write(output / "FAILED.json", dict(created_at=now(), type=type(exc).__name__, error=str(exc),
              traceback=traceback.format_exc(), attempted=attempted, returned=returned,
              seconds=time.monotonic()-start, automatic_retry=False))
        raise


def cold(plan_path, expected, output):
    import numpy as np
    plan, original, base, base_plan_path, _, originals = context(plan_path, expected)
    require(not (output / "FAILED.json").exists(), "failed audit cannot pass cold")
    start = read(output / "STARTED.json")
    complete = read(output / "COMPLETED.json")
    require(start["plan_sha256"] == expected and complete["actual_new_fits"] == 9 and
            start["process_instance"] != PROCESS_INSTANCE, "fresh-process completed audit identity")
    for split in original["splits"]:
        verify_worker(output/split["name"],split,plan,original,base,expected,plan_path.parent)
    rows, arrays = base.load_inputs(original, base_plan_path)
    oof, reports = {}, []
    for split in original["splits"]:
        folder = output / split["name"]
        r = read(folder / "EVALUATION_RETURNED.json")
        require(r["audit_plan_sha256"] == expected and r["base_plan_sha256"] == plan["base_plan"]["sha256"] and
                r["split"] == split["name"] and r["kind"] == split["kind"], "cold split binding")
        require(r["model_binding"] == model_binding(plan, original, base, expected),
                "cold input and decision contract")
        for filename, key in (("model.npz", "model_sha256"), ("RETURNED.json", "worker_return_sha256"),
                              ("FIT_RETURNED.json", "fit_return_sha256"), ("PREDICTIONS.npz", "predictions_sha256"),
                              ("ROW_RESULTS.json", "row_results_sha256")):
            require(digest(folder / filename) == r[key], "cold first return hash: " + filename)
        p, s = base.predict_values(base.load_model(folder / "model.npz"), [arrays[i] for i in split["test"]])
        with np.load(folder / "PREDICTIONS.npz", allow_pickle=False) as saved:
            require(saved["indices"].tolist() == split["test"] and
                    p.shape == s.shape == saved["probabilities"].shape == saved["scores"].shape == (len(split["test"]),13),
                    "cold complete prediction geometry")
            pe, se = float(np.max(np.abs(p-saved["probabilities"]))), float(np.max(np.abs(s-saved["scores"])))
            same = [(x["raw"], x["prediction"]) for x in base.decisions(p)] == [
                (x["raw"], x["prediction"]) for x in base.decisions(saved["probabilities"])]
        require(pe <= 1e-10 and se <= 1e-10 and same, "cold complete numeric and discrete replay")
        chosen = base.decisions(p)
        selected = [rows[i] for i in split["test"]]
        expected_rows = [dict(id=row["id"],truth=row["label"],parent=row["parent"],engine=row["engine"],
                              candidate=candidate,baseline=row["baseline"])
                         for row,candidate in zip(selected,chosen)]
        require(read(folder/"ROW_RESULTS.json") == expected_rows, "cold original row mapping and decisions")
        require(base.metrics(selected, chosen) == r["candidate"] and
                base.metrics(selected, [x["baseline"] for x in selected], raw_definition="r35_family_readout") == r["baseline"],
                "cold complete denominators")
        if split["kind"] == "parent":
            for i,v in zip(split["test"],chosen):
                require(i not in oof, "cold duplicate OOF")
                oof[i] = v
        reports.append(dict(split=split["name"], rows=len(split["test"]), max_probability_error=pe,
                            max_score_error=se, decisions_equal=same))
    require(sorted(oof) == list(range(909,1053)), "cold complete OOF144")
    expected_fits = []
    for split in original["splits"]:
        r = read(output/split["name"]/"EVALUATION_RETURNED.json")
        expected_fits.append({k:r[k] for k in ("split","kind","model_sha256","fit")})
    require(complete["fits"] == expected_fits and complete["actual_evaluation_rows"] == 360,
            "cold all completed model identities")
    c = base.metrics(rows[909:1053], [oof[i] for i in range(909,1053)])
    b = base.metrics(rows[909:1053], [r["baseline"] for r in rows[909:1053]], raw_definition="r35_family_readout")
    checks = base.development_checks(c,b)
    require(c == complete["oof144_candidate"] and b == complete["oof144_baseline"] and
            checks == complete["development_checks"] and all(checks.values()) == complete["development_progress"],
            "cold aggregate and decision")
    write(output / "COLD_REPLAY.json", dict(created_at=now(), process_instance=PROCESS_INSTANCE,
          audit_plan_sha256=expected, model_binding=model_binding(plan,original,base,expected),
          actual_replay_rows=sum(r["rows"] for r in reports), fits=0, passed=True, reports=reports))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify","execute","cold"))
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    plan=args.plan.resolve();output=args.output.resolve()
    if args.mode == "verify":
        p,original,base,bp,_,_=context(plan,args.plan_sha256)
        rows,arrays=base.load_inputs(original,bp)
        print(json.dumps(dict(status="verified",rows=len(rows),frames=sum(len(x) for x in arrays),fits=0)))
    elif args.mode == "cold":
        cold(plan,args.plan_sha256,output)
    else:
        def expired(*_):
            raise TimeoutError("predeclared total execution time exceeded")
        signal.signal(signal.SIGALRM,expired)
        signal.alarm(5400)
        execute(plan,args.plan_sha256,output)


if __name__ == "__main__":
    main()
