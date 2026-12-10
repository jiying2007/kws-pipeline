"""One-pass, counted exact CTC evidence for fourteen fixed unique transcripts.

Only read_f32_verified opens a file, and it accepts a pinned logits.f32 only.
No function reads audio/weights, constructs a model, calibrates a decision,
scores a greedy transcript, or computes forward-backward alignment.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct
from types import FunctionType

from research.english_kws_v7.r41_sequence import sequence_evidence as r41

SCHEMA = "kws-fixed-sequence-readout-v1"
HYPOTHESES = 14
NONEMPTY_HYPOTHESES = 13
BLANK_ID = 0
F32_MAX = float.fromhex("0x1.fffffep+127")


class ReadoutError(ValueError):
    """An input/numeric failure; counts preserve started work if available."""
    def __init__(self, code, counts=None):
        super().__init__(code)
        self.counts = dict(counts or {})


def _need(ok, code):
    if not ok:
        raise ReadoutError(code)


def read_f32_verified(pin, expected_frames, classes=26):
    """Read one registered native matrix once; return Python float rows.

    Admission and the once-only execution claim belong to the caller. This
    reader does not retry. Payload identity is checked before interpreting it.
    """
    _need(isinstance(pin, dict) and set(pin) == {"path", "sha256", "bytes"},
          "READOUT_EXACT_LOGIT_PIN")
    _need(type(expected_frames) is int and expected_frames > 0
          and type(classes) is int and classes >= 2, "READOUT_MATRIX_GEOMETRY")
    _need(isinstance(pin["path"], str), "READOUT_LOGIT_PATH")
    path = Path(pin["path"])
    _need(path.is_absolute() and path.name == "logits.f32", "READOUT_LOGITS_F32_ONLY")
    expected_bytes = expected_frames * classes * 4
    _need(type(pin["bytes"]) is int and pin["bytes"] == expected_bytes,
          "READOUT_PINNED_FRAME_BYTES")
    digest = pin["sha256"]
    _need(isinstance(digest, str) and len(digest) == 64
          and all(char in "0123456789abcdef" for char in digest), "READOUT_SHA256")
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ReadoutError("READOUT_PAYLOAD_READ_FAILED:" + type(error).__name__) from error
    _need(len(raw) == expected_bytes, "READOUT_ACTUAL_FRAME_BYTES")
    _need(hashlib.sha256(raw).hexdigest() == digest, "READOUT_PAYLOAD_SHA256")
    rows = list(struct.iter_unpack("<" + str(classes) + "f", raw))
    _need(len(rows) == expected_frames
          and all(math.isfinite(value) for row in rows for value in row),
          "READOUT_FINITE_F32_MATRIX")
    return rows


def _definitions(logits, hypotheses, family_ids):
    _need(isinstance(logits, (list, tuple)) and len(logits) > 0,
          "READOUT_NONEMPTY_FRAME_SEQUENCE")
    _need(isinstance(logits[0], (list, tuple)) and len(logits[0]) >= 2,
          "READOUT_FULL_VOCABULARY_ROWS")
    frames, classes = len(logits), len(logits[0])
    # R41 validates shape/finiteness again before its sole normalization.
    # Requiring actual finite f32-range numbers excludes accidental strings,
    # bools and extreme binary64 values absent from a native f32 payload.
    _need(all(isinstance(row, (list, tuple)) and len(row) == classes for row in logits),
          "READOUT_RECTANGULAR_LOGITS")
    _need(all(type(value) in (int, float) and abs(value) <= F32_MAX
              and math.isfinite(value) for row in logits for value in row),
          "READOUT_FINITE_F32_RANGE_LOGITS")
    _need(isinstance(hypotheses, list) and len(hypotheses) == HYPOTHESES,
          "READOUT_EXACT_FOURTEEN_HYPOTHESES")
    definitions, ids, tuples = [], set(), set()
    for value in hypotheses:
        _need(isinstance(value, dict) and set(value) == {"id", "token_ids"},
              "READOUT_HYPOTHESIS_FIELDS")
        name, labels = value["id"], value["token_ids"]
        _need(isinstance(name, str) and name and name not in ids, "READOUT_UNIQUE_HYPOTHESIS_IDS")
        _need(isinstance(labels, (list, tuple))
              and all(type(token) is int and 0 < token < classes for token in labels),
              "READOUT_BUILTIN_NONBLANK_TOKEN_IDS")
        token_tuple = tuple(labels)
        _need(token_tuple not in tuples, "READOUT_UNIQUE_TOKEN_TUPLES")
        repeats = sum(left == right for left, right in zip(labels, labels[1:]))
        minimum = r41.minimum_ctc_frames(labels)
        _need(minimum == len(labels) + repeats and frames >= minimum, "READOUT_ALL_HYPOTHESES_REACHABLE")
        definitions.append({"id": name, "token_ids": list(labels), "U": len(labels),
                            "repeat_count": repeats, "minimum_ctc_frames": minimum})
        ids.add(name)
        tuples.add(token_tuple)
    _need(sum(value["U"] == 0 for value in definitions) == 1,
          "READOUT_EXACTLY_ONE_EMPTY_TRANSCRIPT")
    by_id = {value["id"]: value for value in definitions}
    _need(isinstance(family_ids, dict), "READOUT_FAMILIES")
    for name, members in family_ids.items():
        _need(isinstance(name, str) and name and isinstance(members, list)
              and len(members) >= 2 and all(isinstance(member, str) for member in members)
              and len(set(members)) == len(members), "READOUT_FAMILY_MEMBERS")
        _need(all(member in by_id and by_id[member]["U"] > 0 for member in members),
              "READOUT_NONEMPTY_NAMED_FAMILY_MEMBERS")
    return frames, classes, definitions


def _counted_evidence(logits, groups):
    """Execute the unchanged R41 entry code with private counting globals.

    FunctionType rebinds only this invocation's helper names. It does not patch
    R41 module globals, duplicate DP code, or interfere with concurrent calls.
    Counts are started calls; state updates are counted after a DP returns.
    """
    counts = {name: 0 for name in (
        "sequence_evidence_calls", "log_softmax_calls", "ctc_probability_helper_evaluations",
        "nonempty_forward_dp_evaluations", "empty_all_blank_direct_sums", "unreachable_shortcuts",
        "nonempty_recurrence_state_updates", "forward_backward_calls", "new_neural_calls")}
    original_forward, original_softmax = r41._ctc_log_probability_from_log_probs, r41._log_softmax

    def softmax(rows):
        counts["log_softmax_calls"] += 1
        return original_softmax(rows)

    def probability(log_probs, labels, blank_id):
        counts["ctc_probability_helper_evaluations"] += 1
        updates = 0
        if not labels:
            counts["empty_all_blank_direct_sums"] += 1
        elif len(log_probs) < r41.minimum_ctc_frames(labels):
            counts["unreachable_shortcuts"] += 1
        else:
            counts["nonempty_forward_dp_evaluations"] += 1
            updates = (len(log_probs) - 1) * (2 * len(labels) + 1)
        result = original_forward(log_probs, labels, blank_id)
        counts["nonempty_recurrence_state_updates"] += updates
        return result

    scope = dict(r41.sequence_evidence.__globals__)
    scope["_log_softmax"] = softmax
    scope["_ctc_log_probability_from_log_probs"] = probability
    isolated = FunctionType(r41.sequence_evidence.__code__, scope,
                            r41.sequence_evidence.__name__,
                            r41.sequence_evidence.__defaults__,
                            r41.sequence_evidence.__closure__)
    try:
        counts["sequence_evidence_calls"] += 1
        result = isolated(logits, groups, BLANK_ID)
    except Exception as error:
        raise ReadoutError("READOUT_R41_FIRST_RETURN_FAILED:" + type(error).__name__, counts) from error
    return result, counts


def _coverage(log_values, frames, max_states):
    maximum = max(log_values)
    log_mass = (float("-inf") if maximum == float("-inf") else
                maximum + math.log(math.fsum(math.exp(value - maximum) for value in log_values)))
    # Numerical consistency allowance, never a ranking/decision tolerance.
    allowance = 64.0 * math.ulp(1.0) * (frames + 1) * max_states
    _need(not math.isnan(log_mass) and log_mass <= allowance, "READOUT_COVERAGE_EXCEEDS_ONE")
    mass = math.exp(log_mass)
    status = ("exact_zero" if log_mass == float("-inf") else
              "linear_underflow" if mass == 0.0 else
              "positive_rounding_residual" if log_mass > 0.0 else "finite")
    if log_mass > 0.0:
        log_complement, complement, complement_status = None, None, "undefined_positive_rounding_residual"
    elif log_mass == 0.0:
        log_complement, complement, complement_status = None, 0.0, "zero_at_computed_precision"
    elif log_mass == float("-inf"):
        log_complement, complement, complement_status = 0.0, 1.0, "exact_one"
    else:
        log_complement = (math.log1p(-math.exp(log_mass)) if log_mass < -math.log(2.0)
                          else math.log(-math.expm1(log_mass)))
        complement = -math.expm1(log_mass)
        complement_status = "rounded_to_one" if complement == 1.0 else "finite"
    return {"hypothesis_count": len(log_values), "log_probability": log_mass,
            "probability": mass, "probability_status": status,
            "log_complement_probability": log_complement,
            "complement_probability": complement, "complement_status": complement_status,
            "numerical_log_mass_allowance": allowance,
            "semantics": "mass_of_unique_complete_CTC_transcripts;complement_is_all_unlisted_transcripts",
            "empty_transcript_is_background": False}


def _family(name, member_ids, scores):
    all_zero = all(scores[member] == float("-inf") for member in member_ids)
    members = []
    for member in member_ids:
        own = scores[member]
        others = [scores[other] for other in member_ids if other != member]
        rank = None if all_zero else 1 + sum(scores[other] > own for other in member_ids)
        ties = sum(scores[other] == own for other in member_ids)
        # R41 difference(left, right) is right-left.
        margin = r41.log_probability_difference(max(others), own)
        members.append({"id": member, "log_probability": own, "strict_rank": rank,
                        "tie_count": ties, "unique_top": not all_zero and rank == 1 and ties == 1,
                        "margin_vs_best_other": margin})
    return {"id": name, "member_ids": list(member_ids), "members": members,
            "all_zero_probability": all_zero, "preference_defined": not all_zero,
            "preference_defined_semantics": "comparison_is_defined;does_not_assert_a_unique_preference",
            "comparison": "raw_log_probability_on_same_complete_input",
            "tie_rule": "exact_binary64_equality_including_self",
            "conditional_probabilities_emitted": False}


def evaluate_stream(logits, hypotheses, family_ids):
    """Evaluate fourteen unique, reachable singleton hypotheses exactly once.

    The empty transcript is one explicit hypothesis, never a speech/background
    model. Family ranks describe only the supplied hypotheses. No greedy string
    is evaluated and no acceptance decision or qualification is produced.
    """
    frames, classes, definitions = _definitions(logits, hypotheses, family_ids)
    groups = {value["id"]: [value["token_ids"]] for value in definitions}
    evidence, counts = _counted_evidence(logits, groups)
    expected_updates = (frames - 1) * sum(2 * value["U"] + 1 for value in definitions if value["U"])
    expected = {"sequence_evidence_calls": 1, "log_softmax_calls": 1,
                "ctc_probability_helper_evaluations": HYPOTHESES,
                "nonempty_forward_dp_evaluations": NONEMPTY_HYPOTHESES,
                "empty_all_blank_direct_sums": 1, "unreachable_shortcuts": 0,
                "nonempty_recurrence_state_updates": expected_updates,
                "forward_backward_calls": 0, "new_neural_calls": 0}
    try:
        _need(counts == expected, "READOUT_EXACT_MATH_COUNTS")
        scores = {}
        for value in definitions:
            group = evidence["groups"][value["id"]]
            _need(group["variant_count"] == 1, "READOUT_SINGLE_VARIANT_ONLY")
            score = group["variant_log_probabilities"][0]
            _need(math.isfinite(score), "READOUT_FINITE_REACHABLE_LOG_PROBABILITY")
            value["log_probability"] = score
            scores[value["id"]] = score
        coverage = _coverage(list(scores.values()), frames,
                             max(2 * value["U"] + 1 for value in definitions))
        families = {name: _family(name, members, scores) for name, members in family_ids.items()}
    except Exception as error:
        if isinstance(error, ReadoutError):
            error.counts = dict(counts)
            raise
        raise ReadoutError("READOUT_POSTPROCESS_FAILED:" + type(error).__name__, counts) from error
    return {"schema": SCHEMA, "frame_count": frames, "classes": classes, "blank_id": BLANK_ID,
            "hypotheses": definitions, "coverage": coverage, "families": families, "counts": counts,
            "decision": None, "threshold": None, "speech_evidence_status": "UNKNOWN",
            "promotion_allowed": False, "qualification": False,
            "scope": "fixed_complete_transcript_math_readout_only"}

