"""Whole-sequence latent CRF over frozen framewise phoneme posteriors.

All classes share a left-to-right state topology. Every valid path begins in
state zero, ends in the final state, and consumes every input frame exactly
once, either staying in a state or advancing by one. No pooling, cropping,
blank removal, duration resampling, speaker input or class bias is used.

Weights have zero feature mean separately for every class/state. This removes
the constant direction of a posterior simplex; it does not establish source
invariance. This is the ordered-posterior-v1 development model, not a gate or a
product-qualification decision.
"""
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np


SCHEMA = "ordered-posterior-v1"
L2 = 1e-3
MAX_ITERATIONS = 100
MAX_FUNCTION_EVALUATIONS = 150
OPTIMIZER_OPTIONS = {
    "maxiter": MAX_ITERATIONS,
    "maxfun": MAX_FUNCTION_EVALUATIONS,
    "maxls": 20,
    "maxcor": 10,
    "ftol": 2.220446049250313e-9,
    "gtol": 1e-5,
}


def _positive_integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(name)
    return value


def _weight_array(weights, *, require_centered=False):
    value = np.asarray(weights)
    if (value.ndim != 3 or value.dtype != np.float64
            or value.shape[0] < 2 or value.shape[1] < 1 or value.shape[2] < 2):
        raise ValueError("FLOAT64_CLASS_STATE_FEATURE_WEIGHTS_REQUIRED")
    if not np.isfinite(value).all():
        raise ValueError("FINITE_WEIGHTS_REQUIRED")
    if require_centered:
        tolerance = 1e-12 * max(1.0, float(np.max(np.abs(value))))
        if np.max(np.abs(value.mean(axis=-1))) > tolerance:
            raise ValueError("ZERO_FEATURE_MEAN_WEIGHTS_REQUIRED")
    return value


def center_weights(weights):
    """Remove the posterior-simplex constant direction without clipping."""
    value = _weight_array(weights)
    centered = value - value.mean(axis=-1, keepdims=True)
    if not np.isfinite(centered).all():
        raise FloatingPointError("NONFINITE_CENTERED_WEIGHTS")
    return centered


def _sequences(sequences, state_count, feature_count=None):
    arrays = []
    for sequence in sequences:
        value = np.asarray(sequence, dtype=np.float64)
        if (value.ndim != 2 or value.shape[0] < state_count
                or value.shape[1] < 2):
            raise ValueError("FULL_SEQUENCE_WITH_AT_LEAST_STATE_COUNT_FRAMES_REQUIRED")
        if feature_count is None:
            feature_count = value.shape[1]
        if value.shape[1] != feature_count:
            raise ValueError("CONSISTENT_POSTERIOR_DIMENSION_REQUIRED")
        if (not np.isfinite(value).all() or np.any(value < 0.0)
                or np.any(value > 1.0)
                or not np.allclose(value.sum(axis=-1), 1.0, rtol=0.0, atol=1e-6)):
            raise ValueError("FINITE_FRAMEWISE_POSTERIOR_PROBABILITIES_REQUIRED")
        arrays.append(value)
    if not arrays:
        raise ValueError("NONEMPTY_SEQUENCE_COLLECTION_REQUIRED")
    return arrays, feature_count


@dataclass(frozen=True)
class _Batch:
    values: np.ndarray
    lengths: np.ndarray
    indices: np.ndarray


def _pack(arrays, batch_size):
    _positive_integer(batch_size, "POSITIVE_BATCH_SIZE_REQUIRED")
    # Sorting changes computation layout only. Indices restore original order.
    order = np.argsort([len(value) for value in arrays], kind="stable")
    batches = []
    for start in range(0, len(arrays), batch_size):
        indices = order[start:start + batch_size]
        lengths = np.asarray([len(arrays[index]) for index in indices], dtype=np.int64)
        packed = np.zeros((len(indices), int(lengths.max()), arrays[0].shape[1]),
                          dtype=np.float64)
        for row, index in enumerate(indices):
            packed[row, :lengths[row]] = arrays[index]
        batches.append(_Batch(packed, lengths, indices))
    return batches


def forward_backward(emissions, lengths, *, return_posteriors=True):
    """Return exact log partitions and optional conditional state occupancy.

    emissions has shape (batch, padded_frames, classes, states). lengths is an
    integer vector. Padded emissions are ignored, including their gradients.
    Returned occupancy has the same shape as emissions and is zero in padding.
    The first and final valid frames are fixed to the first and final states.
    """
    emissions = np.asarray(emissions, dtype=np.float64)
    lengths = np.asarray(lengths)
    if (emissions.ndim != 4 or min(emissions.shape) < 1
            or not np.isfinite(emissions).all()):
        raise ValueError("FINITE_BATCH_TIME_CLASS_STATE_EMISSIONS_REQUIRED")
    batch, frames, classes, states = emissions.shape
    if (lengths.shape != (batch,) or lengths.dtype.kind not in "iu"
            or np.any(lengths < states) or np.any(lengths > frames)):
        raise ValueError("REACHABLE_INTEGER_SEQUENCE_LENGTHS_REQUIRED")

    alpha = np.full_like(emissions, -np.inf)
    alpha[:, 0, :, 0] = emissions[:, 0, :, 0]
    for frame in range(1, frames):
        previous = alpha[:, frame - 1]
        advance = np.full_like(previous, -np.inf)
        advance[:, :, 1:] = previous[:, :, :-1]
        current = emissions[:, frame] + np.logaddexp(previous, advance)
        alpha[:, frame] = np.where((lengths > frame)[:, None, None], current, -np.inf)
    scores = alpha[np.arange(batch), lengths - 1, :, -1]
    if not np.isfinite(scores).all():
        raise FloatingPointError("NONFINITE_SEQUENCE_LOG_PARTITION")
    if not return_posteriors:
        return scores, None

    beta = np.full_like(emissions, -np.inf)
    beta[np.arange(batch), lengths - 1, :, -1] = 0.0
    for frame in range(frames - 2, -1, -1):
        following = emissions[:, frame + 1] + beta[:, frame + 1]
        advance = np.full_like(following, -np.inf)
        advance[:, :, :-1] = following[:, :, 1:]
        current = np.logaddexp(following, advance)
        beta[:, frame] = np.where((lengths > frame + 1)[:, None, None],
                                 current, beta[:, frame])
    with np.errstate(under="ignore"):
        posterior = np.exp(alpha + beta - scores[:, None, :, None])
    if not np.isfinite(posterior).all():
        raise FloatingPointError("NONFINITE_CONDITIONAL_STATE_POSTERIOR")
    return scores, posterior


def _log_path_count(lengths, state_count):
    # Each state occupies at least one frame: choose the K-1 transitions from
    # T-1 boundaries. This class-independent constant cancels in softmax.
    return np.asarray([math.lgamma(int(length)) - math.lgamma(state_count)
                       - math.lgamma(int(length) - state_count + 1)
                       for length in lengths], dtype=np.float64)


def _emissions(batch, weights):
    classes, states, features = weights.shape
    shape = batch.values.shape[:2] + (classes, states)
    return (batch.values.reshape(-1, features)
            @ weights.reshape(classes * states, features).T).reshape(shape)


def _log_softmax(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    with np.errstate(under="ignore"):
        return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class Objective:
    """Prepared weighted NLL and its exact projected gradient.

    sample_weights must be supplied by the runner's registered group/class
    balancing rule. They are normalized to sum to one; group identifiers never
    enter this object or the model features. All arrays are packed once.
    """

    def __init__(self, sequences, labels, sample_weights, *, class_count=13,
                 state_count=5, batch_size=32):
        self.class_count = _positive_integer(class_count, "AT_LEAST_TWO_CLASSES_REQUIRED", 2)
        self.state_count = _positive_integer(state_count, "POSITIVE_STATE_COUNT_REQUIRED")
        arrays, features = _sequences(sequences, self.state_count)
        self.shape = (self.class_count, self.state_count, features)
        labels = np.asarray(labels)
        weights = np.asarray(sample_weights, dtype=np.float64)
        if (labels.shape != (len(arrays),) or labels.dtype.kind not in "iu"
                or np.any(labels < 0) or np.any(labels >= class_count)):
            raise ValueError("ONE_VALID_INTEGER_CLASS_PER_SEQUENCE_REQUIRED")
        if (weights.shape != (len(arrays),) or not np.isfinite(weights).all()
                or np.any(weights <= 0.0)):
            raise ValueError("ONE_FINITE_POSITIVE_WEIGHT_PER_SEQUENCE_REQUIRED")
        # Scale before summation, so large but finite supplied weights are safe.
        weights = weights / weights.max()
        self.sample_weights = weights / weights.sum()
        if np.any(self.sample_weights <= 0.0):
            raise ValueError("NORMALIZED_SAMPLE_WEIGHTS_MUST_REMAIN_POSITIVE")
        self.labels = labels.astype(np.int64, copy=True)
        self.batches = _pack(arrays, batch_size)
        self.sample_count = len(arrays)
        self.frame_count = sum(len(array) for array in arrays)

    def value_and_gradient(self, flat_weights):
        raw = np.asarray(flat_weights, dtype=np.float64)
        if raw.ndim != 1 or raw.size != math.prod(self.shape):
            raise ValueError("EXACT_FLAT_PARAMETER_SHAPE_REQUIRED")
        if not np.isfinite(raw).all():
            raise FloatingPointError("NONFINITE_PARAMETER_TRIAL")
        weights = center_weights(raw.reshape(self.shape))
        gradient = np.zeros(self.shape, dtype=np.float64)
        value = 0.0
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for batch in self.batches:
                scores, occupancy = forward_backward(_emissions(batch, weights), batch.lengths)
                log_probabilities = _log_softmax(scores)
                labels = self.labels[batch.indices]
                sample_weights = self.sample_weights[batch.indices]
                value -= float(np.dot(sample_weights,
                                      log_probabilities[np.arange(len(labels)), labels]))
                coefficients = np.exp(log_probabilities)
                coefficients[np.arange(len(labels)), labels] -= 1.0
                coefficients *= sample_weights[:, None]
                emission_gradient = occupancy * coefficients[:, None, :, None]
                gradient += (emission_gradient.reshape(-1, self.class_count * self.state_count).T
                             @ batch.values.reshape(-1, self.shape[-1])).reshape(self.shape)
            value += 0.5 * L2 * float(np.sum(weights * weights))
            gradient += L2 * weights
            gradient -= gradient.mean(axis=-1, keepdims=True)
        if not math.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError("NONFINITE_OBJECTIVE_OR_GRADIENT")
        return value, gradient.ravel()


def loss_and_gradient(weights, sequences, labels, sample_weights, *, batch_size=32):
    """Convenience interface for independent gradient checks; gradient is W-shaped."""
    weights = _weight_array(weights)
    objective = Objective(sequences, labels, sample_weights, class_count=weights.shape[0],
                          state_count=weights.shape[1], batch_size=batch_size)
    if objective.shape != weights.shape:
        raise ValueError("WEIGHT_FEATURE_DIMENSION_MISMATCH")
    value, gradient = objective.value_and_gradient(weights.ravel())
    return value, gradient.reshape(weights.shape)


@dataclass(frozen=True)
class Model:
    weights: np.ndarray

    def __post_init__(self):
        value = np.array(_weight_array(self.weights, require_centered=True), copy=True)
        value.setflags(write=False)
        object.__setattr__(self, "weights", value)


@dataclass(frozen=True)
class FitResult:
    model: Model | None
    report: dict


class _EvaluationLimit(Exception):
    pass


def fit(sequences, labels, sample_weights, *, class_count=13, state_count=5, batch_size=32):
    """One zero-initialized, fixed-budget L-BFGS-B attempt with no held-out input.

    A normal iteration/evaluation limit preserves the final completed optimizer
    iterate and reports non-convergence. A numerical failure returns model=None.
    There is no restart, checkpoint competition or threshold selection.
    """
    from scipy.optimize import minimize

    objective = Objective(sequences, labels, sample_weights, class_count=class_count,
                          state_count=state_count, batch_size=batch_size)
    initial = np.zeros(math.prod(objective.shape), dtype=np.float64)
    attempted = completed = iterations = 0
    last = accepted = None

    def evaluate(parameters):
        nonlocal attempted, completed, last, accepted
        if attempted >= MAX_FUNCTION_EVALUATIONS:
            raise _EvaluationLimit()
        attempted += 1
        value, gradient = objective.value_and_gradient(parameters)
        completed += 1
        last = (np.array(parameters, copy=True), value, np.array(gradient, copy=True))
        if accepted is None:
            accepted = last
        return value, gradient

    def callback(parameters):
        nonlocal iterations, accepted
        if last is None or not np.array_equal(parameters, last[0]):
            raise FloatingPointError("OPTIMIZER_ITERATE_HAS_NO_MATCHING_FIRST_RETURN")
        iterations += 1
        accepted = last

    failure = None
    optimizer_failure = None
    try:
        result = minimize(evaluate, initial, method="L-BFGS-B", jac=True,
                          callback=callback, options=dict(OPTIMIZER_OPTIONS))
        terminal = (np.asarray(result.x, dtype=np.float64), float(result.fun),
                    np.asarray(result.jac, dtype=np.float64))
        if (not np.isfinite(terminal[0]).all() or not math.isfinite(terminal[1])
                or not np.isfinite(terminal[2]).all()):
            raise FloatingPointError("NONFINITE_OPTIMIZER_TERMINAL_RETURN")
        bound = None
        for recorded in (accepted, last):
            if (recorded is not None and np.array_equal(terminal[0], recorded[0])
                    and terminal[1] == recorded[1]
                    and np.array_equal(terminal[2], recorded[2])):
                bound = recorded
                break
        if bound is None:
            raise FloatingPointError("OPTIMIZER_TERMINAL_RETURN_NOT_BOUND_TO_EVALUATION")
        terminal = bound
        if int(result.nit) != iterations:
            raise FloatingPointError("OPTIMIZER_ITERATION_COUNT_MISMATCH")
        success, status, message = bool(result.success), int(result.status), str(result.message)
        if status not in (0, 1) or success != (status == 0):
            optimizer_failure = "UNACCEPTED_OPTIMIZER_EXIT: " + message
            success = False
    except _EvaluationLimit:
        terminal = accepted
        success, status, message = False, 1, "FUNCTION_EVALUATION_LIMIT_REACHED"
    except (FloatingPointError, OverflowError) as error:
        terminal = accepted
        failure = str(error)
        success, status, message = False, -1, "NUMERICAL_FAILURE"

    report = {
        "schema": SCHEMA + "-fit",
        "converged": success,
        "status": status,
        "message": message,
        "nit": iterations,
        "nfev": attempted,
        "completed_function_evaluations": completed,
        "objective": None if terminal is None else terminal[1],
        "gradient_l2_norm": None if terminal is None else float(np.linalg.norm(terminal[2])),
        "gradient_infinity_norm": None if terminal is None else float(np.max(np.abs(terminal[2]))),
        "numerical_failure": failure,
        "optimizer_failure": optimizer_failure,
        "sample_count": objective.sample_count,
        "frame_count": objective.frame_count,
        "weight_shape": list(objective.shape),
        "sample_weight_sum": float(objective.sample_weights.sum()),
        "l2": L2,
        "initialization": "zeros",
        "weight_constraint": "zero_feature_mean_per_class_state",
        "optimizer": "L-BFGS-B",
        "optimizer_options": dict(OPTIMIZER_OPTIONS),
        "retry_count": 0,
        "heldout_checkpoint_selection": False,
    }
    model = None
    if failure is None and optimizer_failure is None and terminal is not None:
        model = Model(center_weights(terminal[0].reshape(objective.shape)))
    return FitResult(model, report)


def predict(model, sequences, *, batch_size=32):
    """Predict from posterior frames only; a single 2D array returns C-vectors.

    A collection of sequences returns N-by-C arrays. Scores subtract the common
    log path count, leaving softmax probabilities unchanged. No source identity,
    labels, group weights or threshold can be supplied to this interface.
    """
    if not isinstance(model, Model):
        raise ValueError("ORDERED_POSTERIOR_MODEL_REQUIRED")
    single = isinstance(sequences, np.ndarray) and sequences.ndim == 2
    arrays, _ = _sequences([sequences] if single else sequences,
                           model.weights.shape[1], model.weights.shape[2])
    scores = np.empty((len(arrays), model.weights.shape[0]), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        for batch in _pack(arrays, batch_size):
            result, _ = forward_backward(_emissions(batch, model.weights), batch.lengths,
                                         return_posteriors=False)
            scores[batch.indices] = result - _log_path_count(batch.lengths, model.weights.shape[1])[:, None]
        probabilities = np.exp(_log_softmax(scores))
    return {"probabilities": probabilities[0] if single else probabilities,
            "scores": scores[0] if single else scores}


def _metadata(weights, weights_sha256):
    return {
        "schema": SCHEMA,
        "weight_shape": list(weights.shape),
        "dtype": "float64",
        "weight_constraint": "zero_feature_mean_per_class_state",
        "input": "all_framewise_posteriors_including_blank",
        "topology": "start_0_end_K_minus_1_stay_or_advance_1_full_coverage",
        "score": "log_partition_minus_log_path_count",
        "class_bias": False,
        "l2": L2,
        "weights_sha256": weights_sha256,
    }


def save_model(model, path):
    """Write a deterministic non-pickle archive, refusing to overwrite a file."""
    if not isinstance(model, Model):
        raise ValueError("ORDERED_POSTERIOR_MODEL_REQUIRED")
    weights = _weight_array(model.weights, require_centered=True)
    buffer = io.BytesIO()
    np.lib.format.write_array(buffer, weights, allow_pickle=False)
    payload = buffer.getvalue()
    metadata = _metadata(weights, hashlib.sha256(payload).hexdigest())
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle, zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in (("metadata.json", encoded), ("weights.npy", payload)):
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_STORED
            archive.writestr(entry, content)
    return metadata


def load_model(path):
    """Load exact float64, finite, zero-mean weights after archive hash checks."""
    with zipfile.ZipFile(path, "r") as archive:
        if sorted(archive.namelist()) != ["metadata.json", "weights.npy"]:
            raise ValueError("EXACT_MODEL_ARCHIVE_MEMBERS_REQUIRED")
        encoded = archive.read("metadata.json")
        payload = archive.read("weights.npy")
    metadata = json.loads(encoded)
    weights = np.lib.format.read_array(io.BytesIO(payload), allow_pickle=False)
    model = Model(weights)
    expected = _metadata(model.weights, hashlib.sha256(payload).hexdigest())
    if metadata != expected:
        raise ValueError("EXACT_MODEL_METADATA_AND_WEIGHT_HASH_REQUIRED")
    return model
