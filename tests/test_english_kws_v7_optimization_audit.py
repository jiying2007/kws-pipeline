"""Constructed optimizer-supervision tests; never read or fit actual rows."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import copy
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "research" / "english_kws_v7" / "ordered_posterior"
sys.path.insert(0, str(MODULE))
import ordered_posterior as core
import optimization_audit as audit


class OptimizationAuditTests(unittest.TestCase):
    def setUp(self):
        self.sequences = [np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]),
                          np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])]
        self.labels, self.weights = [0, 1], [1., 1.]
        self.model = core.Model(np.array([[[.2, -.2], [-.2, .2]],
                                         [[-.2, .2], [.2, -.2]]]))
        value, gradient = core.loss_and_gradient(self.model.weights, self.sequences,
                                                 self.labels, self.weights)
        self.expected = {"objective": value, "gradient_l2_norm": float(np.linalg.norm(gradient)),
                         "gradient_infinity_norm": float(np.max(np.abs(gradient)))}

    def run_fit(self, output, optimizer, expected=None):
        with patch("scipy.optimize.minimize", side_effect=optimizer):
            return audit.fit_from_model(core, self.model, self.sequences, self.labels,
                                        self.weights, self.expected if expected is None else expected, output)

    def test_exact_warm_start_original_options_and_ftol_success_are_distinct_from_stationarity(self):
        def successful_plateau(evaluate, initial, **kwargs):
            np.testing.assert_array_equal(initial, self.model.weights.ravel())
            self.assertEqual(kwargs["options"], audit.METHOD["optimizer_options"])
            self.assertEqual(kwargs["options"]["ftol"], core.OPTIMIZER_OPTIONS["ftol"])
            value, gradient = evaluate(initial)
            return SimpleNamespace(x=initial, fun=value, jac=gradient, nit=0, status=0,
                                   success=True, message="RELATIVE REDUCTION REACHED FTOL")
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_fit(temporary, successful_plateau)
            self.assertIsNotNone(result.model)
            self.assertTrue(result.report["optimizer_success"])
            self.assertFalse(result.report["stationary"])
            self.assertFalse(result.report["lbfgs_history_restored"])
            self.assertEqual(result.report["nfev"], 1)
            self.assertEqual(result.report["heldout_rows_predicted"], 0)
            np.testing.assert_array_equal(result.model.weights, self.model.weights)
            for name in ("INITIAL_RETURN.npz", "TERMINAL_RETURN.npz"):
                with np.load(Path(temporary) / name, allow_pickle=False) as returned:
                    np.testing.assert_array_equal(returned["parameters"], self.model.weights.ravel())
                    self.assertEqual(float(returned["objective"]), self.expected["objective"])
            self.assertEqual(len((Path(temporary) / "EVALUATIONS.jsonl").read_text().splitlines()), 1)

    def test_initial_return_mismatch_is_preserved_and_stops_without_retry(self):
        def first(evaluate, initial, **kwargs):
            evaluate(initial)
            self.fail("initial mismatch must stop the optimizer")
        expected = dict(self.expected, objective=self.expected["objective"] + 1.)
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_fit(temporary, first, expected)
            self.assertIsNone(result.model)
            self.assertEqual(result.report["numerical_failure"], "INITIAL_RETURN_MISMATCH:objective")
            self.assertEqual(result.report["nfev"], 1)
            self.assertEqual(result.report["completed_function_evaluations"], 1)
            self.assertEqual(result.report["retry_count"], 0)
            self.assertTrue((Path(temporary) / "INITIAL_RETURN.npz").is_file())
            self.assertFalse((Path(temporary) / "TERMINAL_RETURN.npz").exists())

    def test_function_limit_counts_initial_return_and_keeps_accepted_not_trial_point(self):
        def too_many(evaluate, initial, **kwargs):
            evaluate(initial)
            kwargs["callback"](initial)
            for index in range(1600):
                trial = initial.copy()
                trial[0] += .0001 * (index + 1)
                evaluate(trial)
            self.fail("hard evaluation budget must stop")
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_fit(temporary, too_many)
            self.assertIsNotNone(result.model)
            self.assertEqual(result.report["nfev"], 1500)
            self.assertEqual(result.report["completed_function_evaluations"], 1500)
            self.assertEqual(result.report["nit"], 1)
            self.assertTrue(result.report["budget_exhausted"])
            self.assertFalse(result.report["optimizer_success"])
            np.testing.assert_array_equal(result.model.weights, self.model.weights)
            lines = (Path(temporary) / "EVALUATIONS.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 1500)
            self.assertEqual(json.loads(lines[-1])["nfev"], 1500)
            self.assertEqual(len((Path(temporary) / "ACCEPTED_ITERATES.jsonl").read_text().splitlines()), 2)

    def test_iteration_limit_is_hard_and_terminal_is_last_accepted_return(self):
        def too_many(evaluate, initial, **kwargs):
            for _ in range(1200):
                evaluate(initial)
                kwargs["callback"](initial)
            self.fail("hard iteration budget must stop")
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_fit(temporary, too_many)
            self.assertEqual(result.report["nit"], 1000)
            self.assertEqual(result.report["nfev"], 1000)
            self.assertEqual(result.report["message"], "ITERATION_LIMIT_REACHED")
            self.assertTrue(result.report["budget_exhausted"])
            self.assertIsNotNone(result.model)
            trace = [json.loads(line) for line in
                     (Path(temporary) / "ACCEPTED_ITERATES.jsonl").read_text().splitlines()]
            self.assertEqual([row["nit"] for row in trace], list(range(1001)))
            self.assertEqual(trace[-1]["parameters_sha256"], result.report["terminal_return"]["parameters_sha256"])

    def test_terminal_parameters_objective_gradient_and_iteration_count_are_bound(self):
        for mismatch in ("parameters", "objective", "gradient", "nit"):
            def wrong(evaluate, initial, **kwargs):
                value, gradient = evaluate(initial)
                parameters, gradient, iterations = initial.copy(), gradient.copy(), 0
                if mismatch == "parameters": parameters[0] += .1
                elif mismatch == "objective": value += .1
                elif mismatch == "gradient": gradient[0] += .1
                else: iterations = 1
                return SimpleNamespace(x=parameters, fun=value, jac=gradient, nit=iterations,
                                       status=0, success=True, message="synthetic")
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as temporary:
                result = self.run_fit(temporary, wrong)
                self.assertIsNone(result.model)
                self.assertFalse(result.report["stationary"])
                self.assertEqual(result.report["nfev"], 1)
                self.assertIsNotNone(result.report["numerical_failure"])
                self.assertTrue((Path(temporary) / "TERMINAL_RETURN.npz").is_file())

    def test_abnormal_exit_is_not_a_budget_checkpoint(self):
        def abnormal(evaluate, initial, **kwargs):
            value, gradient = evaluate(initial)
            return SimpleNamespace(x=initial, fun=value, jac=gradient, nit=0, status=2,
                                   success=False, message="ABNORMAL LINE SEARCH")
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_fit(temporary, abnormal)
            self.assertIsNone(result.model)
            self.assertFalse(result.report["budget_exhausted"])
            self.assertFalse(result.report["stationary"])
            self.assertIsNone(result.report["numerical_failure"])
            self.assertIn("ABNORMAL", result.report["optimizer_failure"])

    def test_stationary_requires_actual_gradient_not_optimizer_status(self):
        zero_model = core.Model(np.zeros((2, 2, 2)))
        sequences = [np.full((4, 2), .5), np.full((4, 2), .5)]
        value, gradient = core.loss_and_gradient(zero_model.weights, sequences, [0, 1], [1., 1.])
        expected = {"objective": value, "gradient_l2_norm": 0., "gradient_infinity_norm": 0.}
        def converged(evaluate, initial, **kwargs):
            value, gradient = evaluate(initial)
            return SimpleNamespace(x=initial, fun=value, jac=gradient, nit=0, status=0,
                                   success=True, message="PROJECTED GRADIENT TOLERANCE")
        with tempfile.TemporaryDirectory() as temporary, patch("scipy.optimize.minimize", side_effect=converged):
            result = audit.fit_from_model(core, zero_model, sequences, [0, 1], [1., 1.], expected, temporary)
            self.assertTrue(result.report["stationary"])
            self.assertEqual(result.report["gradient_infinity_norm"], 0.)

    def test_original_return_binds_model_fit_weights_and_full_input_contract(self):
        source = {"split": "person-01", "model": {"sha256": "model"},
                  "fit_return": {"sha256": "fit"}, "train_weights": {"sha256": "weights"}}
        split = {"name": "person-01", "kind": "parent"}
        binding = {"plan_sha256": "original", "snapshot_sha256": "snapshot", "class_order": ["a", "b"],
                   "cuts": {"posterior_at_least": .5, "gap_strictly_above": .15},
                   "input_vocabulary_sha256": "vocab"}
        returned = {"split": "person-01", "kind": "parent", "model_sha256": "model",
                    "fit_return_sha256": "fit", "train_weights_sha256": "weights",
                    "model_binding": binding, "fit": {"objective": .7}}
        completed = {key: returned[key] for key in ("split", "kind", "model_sha256", "fit")}
        audit.validate_original_return(source, returned, split, binding, completed)
        for field in ("model", "fit_return", "train_weights"):
            wrong = copy.deepcopy(source)
            wrong[field]["sha256"] = "replacement"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "ORIGINAL_RETURN_FILE_BINDING"):
                audit.validate_original_return(wrong, returned, split, binding, completed)
        for field in ("plan_sha256", "snapshot_sha256", "class_order", "cuts", "input_vocabulary_sha256"):
            wrong = copy.deepcopy(returned)
            wrong["model_binding"][field] = "replacement"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "ORIGINAL_SNAPSHOT_CLASS_CUT_VOCAB_BINDING"):
                audit.validate_original_return(source, wrong, split, binding, completed)


if __name__ == "__main__":
    unittest.main()
