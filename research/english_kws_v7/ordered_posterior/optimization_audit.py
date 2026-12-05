"""One immutable warm-start optimization audit, never a model-promotion gate.

The saved v1 parameters start a new fit. L-BFGS memory is reset because the v1
archive does not contain it. The exact original Objective is imported without
patching or changing its data, weights, constraints, regularizer or derivatives.
Only training returns are observed here; prediction belongs to the separately
sealed orchestrator after every declared fit has returned.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import traceback

import numpy as np
import scipy


SCHEMA = "kws-ordered-posterior-optimization-audit-v1"
METHOD = {
    "name": "ordered-posterior-v1-optimization-completion-audit",
    "initialization": "exact_saved_v1_weights_with_reset_lbfgs_history",
    "objective": "unchanged_original_Objective",
    "l2": 0.001,
    "class_count": 13,
    "state_count": 5,
    "batch_size": 32,
    "optimizer": "L-BFGS-B",
    "optimizer_options": {"maxiter": 1000, "maxfun": 1500, "maxcor": 10,
                          "maxls": 20, "ftol": 2.220446049250313e-9, "gtol": 1e-5},
    "max_actual_function_evaluations": 1500,
    "stationary_gradient_infinity_norm_at_most": 1e-5,
    "initial_return_match": {"rtol": 1e-8, "atol": 1e-10},
    "automatic_retries": 0,
    "heldout_checkpoint_selection": False,
    "new_neural_calls": 0,
}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_digest(value):
    return hashlib.sha256(np.asarray(value, dtype="<f8").tobytes(order="C")).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    def pairs(items):
        output = {}
        for key, value in items:
            require(key not in output, "DUPLICATE_JSON_KEY")
            output[key] = value
        return output
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _save_return(path, returned):
    parameters, value, gradient = returned
    with Path(path).open("xb") as stream:
        np.savez(stream, parameters=parameters, objective=np.asarray(value), gradient=gradient)


def _summary(returned):
    parameters, value, gradient = returned
    return {
        "objective": value,
        "gradient_l2_norm": float(np.linalg.norm(gradient)),
        "gradient_infinity_norm": float(np.max(np.abs(gradient))),
        "parameters_sha256": array_digest(parameters),
        "gradient_sha256": array_digest(gradient),
    }


class _EvaluationLimit(Exception):
    pass


class _IterationLimit(Exception):
    pass


def fit_from_model(core, initial_model, sequences, labels, sample_weights,
                   expected_initial_report, output):
    """One new training-only fit, recording raw initial/final returns and traces.

    output must be an existing private directory. The original core module is a
    dependency, not modified. Tests may pass smaller model dimensions, whereas
    the CLI requires the registered 13-by-5-by-392 production-development shape.
    The initial objective/gradient evaluation counts against the 1500-call cap.
    """
    from scipy.optimize import minimize

    output = Path(output)
    classes, states, features = initial_model.weights.shape
    objective = core.Objective(sequences, labels, sample_weights, class_count=classes,
                               state_count=states, batch_size=METHOD["batch_size"])
    require(objective.shape == initial_model.weights.shape, "INITIAL_WEIGHT_AND_INPUT_GEOMETRY")
    require(core.L2 == METHOD["l2"], "ORIGINAL_OBJECTIVE_REGULARIZATION")
    initial_parameters = initial_model.weights.ravel().copy()
    start = time.monotonic()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    attempted = completed = iterations = 0
    initial_return = last = accepted = None
    failure = optimizer_failure = None
    budget_exhausted = False

    with (output / "EVALUATIONS.jsonl").open("x") as evaluations, \
            (output / "ACCEPTED_ITERATES.jsonl").open("x") as iterates:
        def append(stream, record):
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

        def evaluate(parameters):
            nonlocal attempted, completed, initial_return, last, accepted
            if attempted >= METHOD["max_actual_function_evaluations"]:
                raise _EvaluationLimit()
            attempted += 1
            try:
                value, gradient = objective.value_and_gradient(parameters)
            except (FloatingPointError, OverflowError) as error:
                write(output / "EVALUATION_FAILED.json", {
                    "nfev": attempted, "completed_function_evaluations": completed,
                    "parameters_sha256": array_digest(parameters), "error": str(error),
                    "created_at": now(),
                })
                raise
            completed += 1
            last = (np.array(parameters, copy=True), value, np.array(gradient, copy=True))
            summary = _summary(last)
            append(evaluations, dict(summary, nfev=attempted, accepted_iterations=iterations,
                                     elapsed_seconds=time.monotonic() - start))
            if initial_return is None:
                initial_return = last
                _save_return(output / "INITIAL_RETURN.npz", last)
                tolerance = METHOD["initial_return_match"]
                for field in ("objective", "gradient_l2_norm", "gradient_infinity_norm"):
                    if not math.isclose(summary[field], expected_initial_report[field],
                                        rel_tol=tolerance["rtol"], abs_tol=tolerance["atol"]):
                        raise FloatingPointError("INITIAL_RETURN_MISMATCH:" + field)
                accepted = last
                append(iterates, dict(summary, nit=0, nfev=attempted,
                                       elapsed_seconds=time.monotonic() - start))
            return value, gradient

        def callback(parameters):
            nonlocal iterations, accepted
            if last is None or not np.array_equal(parameters, last[0]):
                raise FloatingPointError("OPTIMIZER_ITERATE_HAS_NO_MATCHING_FIRST_RETURN")
            iterations += 1
            accepted = last
            append(iterates, dict(_summary(accepted), nit=iterations, nfev=attempted,
                                   elapsed_seconds=time.monotonic() - start))
            if iterations >= METHOD["optimizer_options"]["maxiter"]:
                raise _IterationLimit()

        try:
            result = minimize(evaluate, initial_parameters, method="L-BFGS-B", jac=True,
                              callback=callback, options=dict(METHOD["optimizer_options"]))
            terminal = (np.asarray(result.x, dtype=np.float64), float(result.fun),
                        np.asarray(result.jac, dtype=np.float64))
            if (accepted is None or not np.array_equal(terminal[0], accepted[0])
                    or terminal[1] != accepted[1]
                    or not np.array_equal(terminal[2], accepted[2])):
                raise FloatingPointError("TERMINAL_RETURN_NOT_BOUND_TO_ACCEPTED_EVALUATION")
            if int(result.nit) != iterations:
                raise FloatingPointError("OPTIMIZER_ITERATION_COUNT_MISMATCH")
            terminal = accepted
            optimizer_success = bool(result.success)
            status, message = int(result.status), str(result.message)
            if status not in (0, 1) or optimizer_success != (status == 0):
                optimizer_failure = "UNACCEPTED_OPTIMIZER_EXIT: " + message
                optimizer_success = False
            budget_exhausted = status == 1
        except (_EvaluationLimit, _IterationLimit) as error:
            terminal = accepted
            optimizer_success, status, budget_exhausted = False, 1, True
            message = ("FUNCTION_EVALUATION_LIMIT_REACHED" if isinstance(error, _EvaluationLimit)
                       else "ITERATION_LIMIT_REACHED")
        except (FloatingPointError, OverflowError) as error:
            terminal = accepted
            failure = str(error)
            optimizer_success, status, message = False, -1, "NUMERICAL_OR_BINDING_FAILURE"

    if terminal is not None:
        _save_return(output / "TERMINAL_RETURN.npz", terminal)
    final = _summary(terminal) if terminal is not None else {
        "objective": None, "gradient_l2_norm": None, "gradient_infinity_norm": None,
        "parameters_sha256": None, "gradient_sha256": None,
    }
    first = _summary(initial_return) if initial_return is not None else None
    after = resource.getrusage(resource.RUSAGE_SELF)
    stationary = (failure is None and optimizer_failure is None and terminal is not None
                  and final["gradient_infinity_norm"] <= METHOD["stationary_gradient_infinity_norm_at_most"])
    report = {
        "schema": SCHEMA + "-fit", "method": METHOD,
        "optimizer_success": optimizer_success, "stationary": stationary,
        "budget_exhausted": budget_exhausted, "status": status, "message": message,
        "nit": iterations, "nfev": attempted, "completed_function_evaluations": completed,
        "objective": final["objective"], "gradient_l2_norm": final["gradient_l2_norm"],
        "gradient_infinity_norm": final["gradient_infinity_norm"],
        "initial_return": first, "terminal_return": final,
        "objective_decrease": None if first is None or terminal is None else first["objective"] - final["objective"],
        "numerical_failure": failure, "optimizer_failure": optimizer_failure,
        "sample_count": objective.sample_count, "frame_count": objective.frame_count,
        "weight_shape": list(objective.shape), "sample_weight_sum": float(objective.sample_weights.sum()),
        "initialization": METHOD["initialization"], "lbfgs_history_restored": False,
        "retry_count": 0, "heldout_rows_predicted": 0, "new_neural_calls": 0,
        "elapsed_seconds": time.monotonic() - start,
        "cpu_user_seconds": after.ru_utime - usage.ru_utime,
        "cpu_system_seconds": after.ru_stime - usage.ru_stime,
        "process_peak_rss_bytes": int(after.ru_maxrss * (1024 if sys.platform != "darwin" else 1)),
    }
    model = None
    if failure is None and optimizer_failure is None and terminal is not None:
        model = core.Model(core.center_weights(terminal[0].reshape(objective.shape)))
    return core.FitResult(model, report)


def _pinned_path(root, entry):
    path = (root / entry["path"]).resolve()
    require(path.is_file() and digest(path) == entry["sha256"], "PINNED_FILE_CHANGED:" + entry["path"])
    return path


def _import(name, path):
    require(name not in sys.modules, "FRESH_WORKER_MODULE_NAMESPACE_REQUIRED:" + name)
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def model_binding(base, base_plan_sha256, audit_plan_sha256, runner):
    """Preserve the exact v1 input/decision binding and add the new audit ID."""
    return dict(runner.model_binding(base, base_plan_sha256),
                base_plan_sha256=base_plan_sha256, audit_plan_sha256=audit_plan_sha256)


def validate_original_return(source, returned, split, binding, completed):
    """Bind a proposed warm start to its original saved return, not a new claim."""
    require(returned["split"] == split["name"] == source["split"]
            and returned["kind"] == split["kind"], "ORIGINAL_SPLIT_RETURN_IDENTITY")
    require(returned["model_binding"] == binding, "ORIGINAL_SNAPSHOT_CLASS_CUT_VOCAB_BINDING")
    for source_key, returned_key in (("model", "model_sha256"),
                                     ("fit_return", "fit_return_sha256"),
                                     ("train_weights", "train_weights_sha256")):
        require(source[source_key]["sha256"] == returned[returned_key],
                "ORIGINAL_RETURN_FILE_BINDING:" + source_key)
    require(completed["split"] == returned["split"] and completed["kind"] == returned["kind"]
            and completed["model_sha256"] == returned["model_sha256"]
            and completed["fit"] == returned["fit"], "ORIGINAL_COMPLETE_RETURN_BINDING")


def verify_plan(plan_path, expected_sha256):
    plan_path = Path(plan_path).resolve()
    require(digest(plan_path) == expected_sha256, "AUDIT_PLAN_HASH_CHANGED")
    plan = read(plan_path)
    root = plan_path.parent
    require(plan["schema"] == SCHEMA and plan["method"] == METHOD, "EXACT_AUDIT_METHOD_REQUIRED")
    require(plan["fits"] == 9 and plan["formal_G1"] is False
            and plan["product_qualification"] is False, "NINE_DEVELOPMENT_FITS_ONLY")
    require(type(plan["maximum_seconds_per_fit"]) is int and plan["maximum_seconds_per_fit"] > 0,
            "POSITIVE_FIT_TIME_LIMIT")
    require(plan["runtime"] == {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__},
            "EXACT_RUNTIME_REQUIRED")
    require(all(os.environ.get(key) == value for key, value in plan["environment"].items()),
            "THREAD_AND_OFFLINE_ENVIRONMENT")
    require(len({entry["name"] for entry in plan["code"]}) == len(plan["code"]), "UNIQUE_CODE_PINS")
    code_paths = {entry["name"]: _pinned_path(root, entry) for entry in plan["code"]}
    require(code_paths.get("optimization_audit.py") == Path(__file__).resolve(), "ACTUAL_WORKER_SOURCE_PIN")
    require({entry["name"] for entry in plan["base_code"]} == {"ordered_posterior.py", "run_development.py"}
            and len(plan["base_code"]) == 2, "BOTH_ORIGINAL_EXECUTABLES_REQUIRED")
    base_paths = {entry["name"]: _pinned_path(root, entry) for entry in plan["base_code"]}
    base_plan_path = _pinned_path(root, plan["base_plan"])
    core = _import("ordered_posterior", base_paths["ordered_posterior.py"])
    runner = _import("optimization_audit_original_runner", base_paths["run_development.py"])
    base = runner.verify_plan(base_plan_path, plan["base_plan"]["sha256"])
    require(plan["runtime"] == base["runtime"] and plan["environment"] == base["environment"],
            "ORIGINAL_RUNTIME_AND_ENVIRONMENT")
    require([entry["split"] for entry in plan["source_models"]] == [split["name"] for split in base["splits"]],
            "EXACT_NINE_WARM_START_BINDINGS")
    required_returns = {"COMPLETED.json", "COLD_REPLAY.json"} | {
        split["name"] + "/RETURNED.json" for split in base["splits"]}
    require(len(plan["base_returns"]) == 11
            and {entry["name"] for entry in plan["base_returns"]} == required_returns,
            "ALL_ELEVEN_ORIGINAL_RETURN_PINS")
    base_returns = {entry["name"]: read(_pinned_path(root, entry)) for entry in plan["base_returns"]}
    complete, cold = base_returns["COMPLETED.json"], base_returns["COLD_REPLAY.json"]
    require(complete["actual_fits"] == 9 and len(complete["fits"]) == 9
            and [entry["split"] for entry in complete["fits"]] == [split["name"] for split in base["splits"]],
            "COMPLETE_ORIGINAL_NINE_FITS")
    require(cold["passed"] is True and cold["fits"] == 0
            and [entry["split"] for entry in cold["reports"]] == [split["name"] for split in base["splits"]],
            "COMPLETE_ORIGINAL_COLD_REPLAY")
    original_binding = runner.model_binding(base, plan["base_plan"]["sha256"])
    for entry, split, completed in zip(plan["source_models"], base["splits"], complete["fits"]):
        for name in ("model", "fit_return", "train_weights"):
            _pinned_path(root, entry[name])
        returned = base_returns[split["name"] + "/RETURNED.json"]
        validate_original_return(entry, returned, split, original_binding, completed)
        require(read(_pinned_path(root, entry["fit_return"])) == returned["fit"],
                "ORIGINAL_FIT_RAW_AND_EMBEDDED_RETURN")
    return plan, base, base_plan_path, core, runner


def run_one(plan_path, expected_sha256, split_name, output):
    plan_path = Path(plan_path).resolve()
    plan, base, base_plan_path, core, runner = verify_plan(plan_path, expected_sha256)
    split = next((value for value in base["splits"] if value["name"] == split_name), None)
    require(split is not None, "DECLARED_SPLIT_REQUIRED")
    entry = next(value for value in plan["source_models"] if value["split"] == split_name)
    output = Path(output)
    output.mkdir(mode=0o700)
    start = time.monotonic()
    write(output / "STARTED.json", {
        "created_at": now(), "pid": os.getpid(), "split": split_name,
        "plan_sha256": expected_sha256, "base_plan_sha256": plan["base_plan"]["sha256"],
        "source_model": entry, "new_fit_attempt": 1, "lbfgs_history_restored": False,
        "heldout_predictions_before_final": 0,
    })
    try:
        rows, arrays = runner.load_inputs(base, base_plan_path)
        model_path = _pinned_path(plan_path.parent, entry["model"])
        initial_model = core.load_model(model_path)
        require(initial_model.weights.shape == (13, 5, 392), "ORIGINAL_MODEL_GEOMETRY")
        prior = read(_pinned_path(plan_path.parent, entry["fit_return"]))
        require(prior["status"] == 1 and prior["nit"] == 100 and prior["converged"] is False
                and prior["numerical_failure"] is None and prior["optimizer_failure"] is None,
                "DECLARED_UNCONVERGED_V1_RETURN")
        train = split["train"]
        weights = runner.sample_weights(rows, train)
        weights_path = _pinned_path(plan_path.parent, entry["train_weights"])
        with np.load(weights_path, allow_pickle=False) as original:
            require(np.array_equal(original["indices"], np.asarray(train))
                    and np.array_equal(original["weights"], weights), "EXACT_ORIGINAL_TRAIN_WEIGHTS")
        labels = np.asarray([runner.CLASSES.index(rows[index]["label"]) for index in train], dtype=np.int64)
        result = fit_from_model(core, initial_model, [arrays[index] for index in train],
                                labels, weights, prior, output)
        write(output / "FIT_RETURNED.json", result.report)
        require(result.model is not None, "NUMERICAL_OR_OPTIMIZER_FAILURE_NO_RETRY")
        core.save_model(result.model, output / "model.npz")
        paths = ["INITIAL_RETURN.npz", "TERMINAL_RETURN.npz", "EVALUATIONS.jsonl",
                 "ACCEPTED_ITERATES.jsonl", "FIT_RETURNED.json", "model.npz"]
        returned = {
            "created_at": now(), "pid": os.getpid(), "split": split_name, "kind": split["kind"],
            "plan_sha256": expected_sha256, "source_model_sha256": entry["model"]["sha256"],
            "source_fit_return_sha256": entry["fit_return"]["sha256"],
            "source_train_weights_sha256": entry["train_weights"]["sha256"],
            "model_binding": model_binding(base, plan["base_plan"]["sha256"], expected_sha256, runner),
            "source_return_sha256": next(item["sha256"] for item in plan["base_returns"]
                                           if item["name"] == split_name + "/RETURNED.json"),
            "fit": result.report, "artifacts": {name: digest(output / name) for name in paths},
            "new_fit_attempts": 1, "head_predictions": 0, "new_neural_calls": 0,
            "elapsed_seconds": time.monotonic() - start,
        }
        write(output / "RETURNED.json", returned)
        return returned
    except BaseException as error:
        write(output / "FAILED.json", {"created_at": now(), "split": split_name,
              "error": str(error), "type": type(error).__name__, "traceback": traceback.format_exc(),
              "elapsed_seconds": time.monotonic() - start, "automatic_retry": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # The plan digest is checked before its timeout is consumed; full source and
    # dependency verification occurs again inside run_one before any fitting.
    require(digest(args.plan) == args.plan_sha256, "AUDIT_PLAN_HASH_CHANGED")
    seconds = read(args.plan)["maximum_seconds_per_fit"]
    require(type(seconds) is int and seconds > 0, "POSITIVE_FIT_TIME_LIMIT")
    def timed_out(*_):
        raise TimeoutError("FROZEN_PER_FIT_TIME_LIMIT_EXCEEDED")
    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(seconds)
    returned = run_one(args.plan, args.plan_sha256, args.split, args.output)
    signal.alarm(0)
    print(json.dumps({"split": args.split, "stationary": returned["fit"]["stationary"],
                      "nit": returned["fit"]["nit"], "nfev": returned["fit"]["nfev"]}), flush=True)


if __name__ == "__main__":
    main()
