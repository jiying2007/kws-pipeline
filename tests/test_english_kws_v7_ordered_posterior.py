"""Synthetic numerical contracts; no archived data, model assets or neural calls."""
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "research" / "english_kws_v7" / "ordered_posterior"
sys.path.insert(0, str(MODULE))
import ordered_posterior as op


def enumerate_paths(emissions):
    """Independent explicit sum over all compositions into nonempty states."""
    frames, states = emissions.shape
    paths, scores = [], []
    for boundaries in combinations(range(1, frames), states - 1):
        edges = (0,) + boundaries + (frames,)
        path = [state for state in range(states)
                for _ in range(edges[state], edges[state + 1])]
        paths.append(path)
        scores.append(sum(float(emissions[frame, state]) for frame, state in enumerate(path)))
    maximum = max(scores)
    masses = [math.exp(score - maximum) for score in scores]
    total = sum(masses)
    posterior = np.zeros_like(emissions)
    for path, mass in zip(paths, masses):
        for frame, state in enumerate(path):
            posterior[frame, state] += mass / total
    return maximum + math.log(total), posterior


class OrderedPosteriorTests(unittest.TestCase):
    def setUp(self):
        self.a = np.asarray([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        self.b = self.a[::-1].copy()
        self.weights = np.asarray([[[4., -4.], [-4., 4.]],
                                   [[-4., 4.], [4., -4.]]])

    def test_partitions_and_posteriors_match_exhaustive_paths(self):
        generator = np.random.default_rng(23)
        emissions = generator.normal(size=(2, 6, 3, 3))
        lengths = np.asarray([4, 6])
        actual_scores, actual_posterior = op.forward_backward(emissions, lengths)
        for batch, length in enumerate(lengths):
            for label in range(3):
                score, posterior = enumerate_paths(emissions[batch, :length, label])
                self.assertAlmostEqual(actual_scores[batch, label], score, places=12)
                np.testing.assert_allclose(actual_posterior[batch, :length, label],
                                           posterior, rtol=1e-12, atol=1e-12)
            self.assertTrue(np.all(actual_posterior[batch, length:] == 0.0))

    def test_full_coverage_endpoints_and_common_path_count(self):
        lengths = np.asarray([5, 7])
        scores, posterior = op.forward_backward(np.zeros((2, 7, 13, 5)), lengths)
        for row, length in enumerate(lengths):
            np.testing.assert_allclose(scores[row], math.log(math.comb(int(length) - 1, 4)),
                                       atol=1e-12)
            np.testing.assert_allclose(posterior[row, :length].sum(axis=-1), 1.0,
                                       rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(posterior[row, 0, :, 0], 1.0, atol=1e-12)
            np.testing.assert_allclose(posterior[row, length - 1, :, -1], 1.0, atol=1e-12)
            self.assertTrue(np.all(posterior[row, 0, :, 1:] == 0.0))
            self.assertTrue(np.all(posterior[row, length - 1, :, :-1] == 0.0))
        # T=K has exactly one path; every intermediate state must be visited.
        np.testing.assert_allclose(posterior[0, :5, 0], np.eye(5), atol=1e-12)

    def test_padding_never_changes_partition_or_occupancy(self):
        generator = np.random.default_rng(9)
        short = generator.normal(size=(1, 4, 2, 2))
        padded = np.concatenate([short, np.full((1, 3, 2, 2), 1e6)], axis=1)
        short_scores, short_posterior = op.forward_backward(short, np.asarray([4]))
        scores, posterior = op.forward_backward(padded, np.asarray([4]))
        np.testing.assert_array_equal(scores, short_scores)
        np.testing.assert_array_equal(posterior[:, :4], short_posterior)
        self.assertTrue(np.all(posterior[:, 4:] == 0.0))

    def test_exact_loss_gradient_matches_central_differences(self):
        sequences = [np.asarray([[.7, .2, .1], [.2, .7, .1], [.1, .1, .8]]),
                     np.asarray([[.1, .2, .7], [.1, .8, .1], [.8, .1, .1], [.4, .4, .2]])]
        weights = np.random.default_rng(11).normal(scale=.3, size=(2, 2, 3))
        labels, sample_weights = np.asarray([0, 1]), np.asarray([1., 3.])
        objective = op.Objective(sequences, labels, sample_weights, class_count=2,
                                 state_count=2, batch_size=1)
        value, analytic = objective.value_and_gradient(weights.ravel())
        self.assertTrue(math.isfinite(value))
        epsilon = 1e-6
        numerical = np.zeros(weights.size)
        for index in range(weights.size):
            positive, negative = weights.ravel().copy(), weights.ravel().copy()
            positive[index] += epsilon
            negative[index] -= epsilon
            numerical[index] = (objective.value_and_gradient(positive)[0]
                                - objective.value_and_gradient(negative)[0]) / (2 * epsilon)
        np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=2e-9)
        np.testing.assert_allclose(analytic.reshape(weights.shape).mean(axis=-1), 0.0,
                                   rtol=0.0, atol=1e-15)

    def test_sample_weights_normalize_and_raw_constant_directions_are_removed(self):
        first = op.loss_and_gradient(self.weights, [self.a, self.b], [0, 1], [1., 3.])
        shifted = self.weights + np.asarray([[3., -5.], [7., 2.]])[:, :, None]
        second = op.loss_and_gradient(shifted, [self.a, self.b], [0, 1], [1e300, 3e300])
        self.assertAlmostEqual(first[0], second[0], places=12)
        np.testing.assert_allclose(first[1], second[1], atol=1e-14, rtol=1e-14)
        # This tests the chosen projected parameterization, not an equivalence
        # between the constrained model and an unconstrained latent CRF.

    def test_batch_packing_preserves_loss_gradient_and_prediction_order(self):
        sequences = [self.a, np.vstack([self.b, self.b[-1:]]), self.b]
        labels, sample_weights = [0, 1, 1], [1., 2., 3.]
        small = op.loss_and_gradient(self.weights, sequences, labels, sample_weights, batch_size=1)
        packed = op.loss_and_gradient(self.weights, sequences, labels, sample_weights, batch_size=3)
        self.assertAlmostEqual(small[0], packed[0], places=12)
        np.testing.assert_allclose(small[1], packed[1], rtol=1e-12, atol=1e-12)
        model = op.Model(self.weights)
        p1 = op.predict(model, sequences, batch_size=1)
        p3 = op.predict(model, sequences, batch_size=3)
        np.testing.assert_allclose(p1["scores"], p3["scores"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p1["probabilities"], p3["probabilities"], rtol=1e-12, atol=1e-12)

    def test_equal_bags_with_different_order_produce_different_decisions(self):
        np.testing.assert_array_equal(self.a.mean(axis=0), self.b.mean(axis=0))
        prediction = op.predict(op.Model(self.weights), [self.a, self.b])
        self.assertGreater(prediction["probabilities"][0, 0], .99)
        self.assertGreater(prediction["probabilities"][1, 1], .99)

    def test_zero_weights_give_uniform_thirteen_class_probabilities(self):
        model = op.Model(np.zeros((13, 5, 3), dtype=np.float64))
        sequence = np.tile([.2, .3, .5], (9, 1))
        result = op.predict(model, sequence)
        self.assertEqual(result["probabilities"].shape, (13,))
        np.testing.assert_allclose(result["probabilities"], 1. / 13., rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(result["scores"], 0.0, atol=1e-12)

    def test_invalid_sequences_labels_weights_and_lengths_fail(self):
        invalid_sequences = (
            [], [np.ones((1, 2)) / 2], [np.asarray([[.5, -.5], [.5, .5]])],
            [np.ones((2, 2))], [np.full((2, 2), np.nan)],
            [self.a, np.ones((3, 3)) / 3],
        )
        for sequences in invalid_sequences:
            with self.subTest(sequences=str(sequences)):
                with self.assertRaises(ValueError):
                    op.Objective(sequences, [0], [1.], class_count=2, state_count=2)
        for labels, sample_weights in (([True, False], [1., 1.]), ([0., 1.], [1., 1.]),
                                       ([0, 2], [1., 1.]), ([0, 1], [0., 1.]),
                                       ([0, 1], [-1., 1.]), ([0, 1], [np.nan, 1.])):
            with self.subTest(labels=labels, sample_weights=sample_weights):
                with self.assertRaises(ValueError):
                    op.Objective([self.a, self.b], labels, sample_weights,
                                 class_count=2, state_count=2)
        for lengths in ([1], [5], [2.0], [True]):
            with self.subTest(lengths=lengths):
                with self.assertRaises(ValueError):
                    op.forward_backward(np.zeros((1, 4, 2, 2)), lengths)
        with self.assertRaises(ValueError):
            op.Model(np.ones((2, 2, 2), dtype=np.float64))
        with self.assertRaises(ValueError):
            op.Model(self.weights.astype(np.float32))

    def test_tiny_synthetic_optimizer_integration_has_fixed_budget(self):
        result = op.fit([self.a, self.b], [0, 1], [1., 1.], class_count=2, state_count=2)
        self.assertIsNotNone(result.model)
        self.assertTrue(result.report["converged"], result.report)
        self.assertLessEqual(result.report["nit"], 100)
        self.assertLessEqual(result.report["nfev"], 150)
        self.assertEqual(result.report["completed_function_evaluations"], result.report["nfev"])
        self.assertLess(result.report["objective"], math.log(2))
        self.assertEqual(result.report["optimizer_options"], op.OPTIMIZER_OPTIONS)
        np.testing.assert_allclose(result.model.weights.mean(axis=-1), 0.0, atol=1e-12)

    def test_hard_evaluation_limit_preserves_last_completed_optimizer_iterate(self):
        def excess_evaluations(evaluate, initial, **kwargs):
            evaluate(initial)
            kwargs["callback"](initial)
            # Simulate a line search which proposes many unaccepted trial points.
            for attempt in range(200):
                trial = initial.copy()
                trial[0] = .01 * (attempt + 1)
                evaluate(trial)
            self.fail("hard evaluation limit must stop before this point")

        with patch("scipy.optimize.minimize", side_effect=excess_evaluations):
            result = op.fit([self.a, self.b], [0, 1], [1., 1.], class_count=2, state_count=2)
        self.assertFalse(result.report["converged"])
        self.assertEqual(result.report["nfev"], 150)
        self.assertEqual(result.report["completed_function_evaluations"], 150)
        self.assertEqual(result.report["nit"], 1)
        self.assertEqual(result.report["message"], "FUNCTION_EVALUATION_LIMIT_REACHED")
        np.testing.assert_array_equal(result.model.weights, 0.0)
        self.assertAlmostEqual(result.report["objective"], math.log(2), places=12)

    def test_numerical_failure_stops_without_model_or_retry(self):
        with patch.object(op.Objective, "value_and_gradient", side_effect=FloatingPointError("synthetic failure")):
            result = op.fit([self.a, self.b], [0, 1], [1., 1.], class_count=2, state_count=2)
        self.assertIsNone(result.model)
        self.assertFalse(result.report["converged"])
        self.assertEqual(result.report["nfev"], 1)
        self.assertEqual(result.report["completed_function_evaluations"], 0)
        self.assertEqual(result.report["retry_count"], 0)
        self.assertEqual(result.report["numerical_failure"], "synthetic failure")

    def test_terminal_weights_objective_and_gradient_bind_to_completed_evaluation(self):
        for changed in ("weights", "objective", "gradient"):
            def mismatched_terminal(evaluate, initial, **kwargs):
                value, gradient = evaluate(initial)
                parameters, gradient = initial.copy(), gradient.copy()
                if changed == "weights":
                    parameters[0] += .1
                elif changed == "objective":
                    value += 1.0
                else:
                    gradient[0] += .1
                return SimpleNamespace(x=parameters, fun=value, jac=gradient,
                                       success=True, status=0, message="synthetic", nit=0)
            with self.subTest(changed=changed):
                with patch("scipy.optimize.minimize", side_effect=mismatched_terminal):
                    result = op.fit([self.a, self.b], [0, 1], [1., 1.], class_count=2, state_count=2)
                self.assertIsNone(result.model)
                self.assertFalse(result.report["converged"])
                self.assertEqual(result.report["nfev"], 1)
                self.assertEqual(result.report["completed_function_evaluations"], 1)
                self.assertEqual(result.report["numerical_failure"],
                                 "OPTIMIZER_TERMINAL_RETURN_NOT_BOUND_TO_EVALUATION")
                self.assertAlmostEqual(result.report["objective"], math.log(2), places=12)

    def test_abnormal_optimizer_exit_is_failure_not_a_budget_checkpoint(self):
        def abnormal(evaluate, initial, **kwargs):
            value, gradient = evaluate(initial)
            return SimpleNamespace(x=initial, fun=value, jac=gradient, success=False,
                                   status=2, message="ABNORMAL: LINE SEARCH FAILED", nit=0)
        with patch("scipy.optimize.minimize", side_effect=abnormal):
            result = op.fit([self.a, self.b], [0, 1], [1., 1.], class_count=2, state_count=2)
        self.assertIsNone(result.model)
        self.assertFalse(result.report["converged"])
        self.assertIsNone(result.report["numerical_failure"])
        self.assertIn("ABNORMAL", result.report["optimizer_failure"])
        self.assertEqual(result.report["nfev"], 1)
        self.assertEqual(result.report["retry_count"], 0)

    def test_deterministic_save_load_and_fresh_process_prediction(self):
        model = op.Model(self.weights)
        expected = op.predict(model, [self.a, self.b])
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "first.npz", Path(temporary) / "second.npz"
            op.save_model(model, first)
            op.save_model(model, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with self.assertRaises(FileExistsError):
                op.save_model(model, first)
            restored = op.predict(op.load_model(first), [self.a, self.b])
            for name in ("probabilities", "scores"):
                np.testing.assert_array_equal(expected[name], restored[name])
            script = (
                "import json,sys,numpy as np;sys.path.insert(0,sys.argv[1]);"
                "import ordered_posterior as m;"
                "a=np.array([[1.,0.],[1.,0.],[0.,1.],[0.,1.]]);"
                "p=m.predict(m.load_model(sys.argv[2]),[a,a[::-1].copy()]);"
                "print(json.dumps({k:v.tolist() for k,v in p.items()},allow_nan=False))"
            )
            cold = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(MODULE), str(first)],
                                  check=True, capture_output=True, text=True, timeout=30)
            returned = json.loads(cold.stdout)
            for name in ("probabilities", "scores"):
                np.testing.assert_array_equal(expected[name], np.asarray(returned[name]))


if __name__ == "__main__":
    unittest.main()
