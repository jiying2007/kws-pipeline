"""Order-aware CTC evidence primitives for the KWS V7 R41 research track.

This module computes sequence evidence only. It does not make wake-word
decisions, fit thresholds, read labels, or authorize model promotion.
"""
import math


def _logsumexp(values):
    values = list(values)
    if not values:
        return float("-inf")
    maximum = max(values)
    if maximum == float("-inf"):
        return maximum
    if maximum == float("inf"):
        return maximum
    return maximum + math.log(sum(math.exp(value - maximum)
                                 for value in values if value != float("-inf")))


def _validate_logits(logits, blank_id):
    try:
        frame_count = len(logits)
        vocab_size = len(logits[0]) if frame_count else 0
    except (TypeError, IndexError):
        raise ValueError("R41_LOGITS_SEQUENCE_REQUIRED")
    if frame_count < 1 or vocab_size < 2:
        raise ValueError("R41_NONEMPTY_LOGITS_REQUIRED")
    if type(blank_id) is not int or not 0 <= blank_id < vocab_size:
        raise ValueError("R41_BLANK_ID")
    rows = []
    for row in logits:
        if len(row) != vocab_size:
            raise ValueError("R41_RECTANGULAR_LOGITS")
        values = [float(value) for value in row]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("R41_FINITE_LOGITS_REQUIRED")
        rows.append(values)
    return rows, frame_count, vocab_size


def _validate_labels(labels, vocab_size, blank_id):
    if not isinstance(labels, (list, tuple)):
        raise ValueError("R41_LABEL_SEQUENCE_REQUIRED")
    result = []
    for label in labels:
        if type(label) is not int or not 0 <= label < vocab_size or label == blank_id:
            raise ValueError("R41_LABEL_ID")
        result.append(label)
    return result


def _log_softmax(rows):
    result = []
    for row in rows:
        maximum = max(row)
        shifted = [value - maximum for value in row]
        # Keep the normalizer in the shifted coordinate system. Adding it to a
        # large common offset first can round it away and produce probabilities
        # whose sum exceeds one, even when every input logit is finite.
        normalizer = math.log(sum(math.exp(value) for value in shifted))
        result.append([value - normalizer for value in shifted])
    return result


def minimum_ctc_frames(labels):
    """Minimum frames needed to emit labels after CTC collapse."""
    if not isinstance(labels, (list, tuple)):
        raise ValueError("R41_LABEL_SEQUENCE_REQUIRED")
    if any(type(label) is not int for label in labels):
        raise ValueError("R41_LABEL_ID")
    repeats = sum(1 for left, right in zip(labels, labels[1:]) if left == right)
    return len(labels) + repeats


def _ctc_log_probability_from_log_probs(log_probs, labels, blank_id):
    frame_count = len(log_probs)
    if not labels:
        return sum(row[blank_id] for row in log_probs)
    if frame_count < minimum_ctc_frames(labels):
        return float("-inf")
    extended = [blank_id]
    for label in labels:
        extended.extend((label, blank_id))
    state_count = len(extended)

    previous = [float("-inf")] * state_count
    previous[0] = log_probs[0][blank_id]
    previous[1] = log_probs[0][labels[0]]

    for frame in range(1, frame_count):
        current = [float("-inf")] * state_count
        for state, token in enumerate(extended):
            sources = [previous[state]]
            if state >= 1:
                sources.append(previous[state - 1])
            if (state >= 2 and token != blank_id
                    and token != extended[state - 2]):
                sources.append(previous[state - 2])
            current[state] = log_probs[frame][token] + _logsumexp(sources)
        previous = current

    return _logsumexp((previous[-1], previous[-2]))


def ctc_log_probability(logits, labels, blank_id):
    """Exact whole-utterance CTC log probability for one token sequence."""
    rows, frame_count, vocab_size = _validate_logits(logits, blank_id)
    labels = _validate_labels(labels, vocab_size, blank_id)
    return _ctc_log_probability_from_log_probs(_log_softmax(rows), labels, blank_id)


def _weighted_quantile(weights, quantile):
    total = sum(weights)
    if total <= 0.0:
        return None
    target = total * quantile
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if cumulative >= target:
            return index
    return len(weights) - 1


def ctc_alignment_summary(logits, labels, blank_id):
    """Return forward-backward token occupancy on the complete input.

    Frame positions are relative to the supplied logits. The result is a
    model-conditioned alignment summary, not an acoustic boundary or truth
    label. Conditioning on a complete label sequence forces every reachable
    label to occur, even if that sequence has negligible acoustic likelihood.
    Positive token occupancy therefore does not prove utterance completeness.
    """
    rows, frame_count, vocab_size = _validate_logits(logits, blank_id)
    labels = _validate_labels(labels, vocab_size, blank_id)
    log_probs = _log_softmax(rows)
    semantics = {
        "alignment_conditioning": "complete_label_sequence",
        "completeness_verified": False,
    }
    if not labels:
        return {
            **semantics,
            "reachable": True,
            "log_probability": sum(row[blank_id] for row in log_probs),
            "tokens": [],
            "frame_count": frame_count,
        }
    if frame_count < minimum_ctc_frames(labels):
        return {
            **semantics,
            "reachable": False,
            "log_probability": float("-inf"),
            "tokens": [],
            "frame_count": frame_count,
        }

    extended = [blank_id]
    for label in labels:
        extended.extend((label, blank_id))
    state_count = len(extended)

    alpha = [[float("-inf")] * state_count for _ in range(frame_count)]
    alpha[0][0] = log_probs[0][blank_id]
    alpha[0][1] = log_probs[0][labels[0]]
    for frame in range(1, frame_count):
        prior = alpha[frame - 1]
        current = alpha[frame]
        for state, token in enumerate(extended):
            sources = [prior[state]]
            if state >= 1:
                sources.append(prior[state - 1])
            if (state >= 2 and token != blank_id
                    and token != extended[state - 2]):
                sources.append(prior[state - 2])
            current[state] = log_probs[frame][token] + _logsumexp(sources)

    log_probability = _logsumexp((alpha[-1][-1], alpha[-1][-2]))
    if log_probability == float("-inf"):
        return {
            **semantics,
            "reachable": False,
            "log_probability": log_probability,
            "tokens": [],
            "frame_count": frame_count,
        }

    beta = [[float("-inf")] * state_count for _ in range(frame_count)]
    beta[-1][-1] = 0.0
    beta[-1][-2] = 0.0
    for frame in range(frame_count - 2, -1, -1):
        following = beta[frame + 1]
        current = beta[frame]
        next_log_probs = log_probs[frame + 1]
        for state, token in enumerate(extended):
            candidates = [next_log_probs[token] + following[state]]
            if state + 1 < state_count:
                next_state = state + 1
                candidates.append(next_log_probs[extended[next_state]] + following[next_state])
            if (state + 2 < state_count
                    and extended[state + 2] != blank_id
                    and extended[state + 2] != token):
                next_state = state + 2
                candidates.append(next_log_probs[extended[next_state]] + following[next_state])
            current[state] = _logsumexp(candidates)

    token_summaries = []
    for token_index, label in enumerate(labels):
        state = 2 * token_index + 1
        posterior = []
        for frame in range(frame_count):
            log_mass = alpha[frame][state] + beta[frame][state] - log_probability
            posterior.append(math.exp(log_mass) if log_mass > -745.0 else 0.0)
        mass = sum(posterior)
        if mass <= 0.0:
            token_summaries.append({
                "token_id": label,
                "expected_frame": None,
                "occupancy_frames": 0.0,
                "start_frame_q10": None,
                "end_frame_q90": None,
                "peak_posterior": 0.0,
            })
            continue
        expected = sum(frame * value for frame, value in enumerate(posterior)) / mass
        token_summaries.append({
            "token_id": label,
            "expected_frame": expected,
            "occupancy_frames": mass,
            "start_frame_q10": _weighted_quantile(posterior, 0.10),
            "end_frame_q90": _weighted_quantile(posterior, 0.90),
            "peak_posterior": max(posterior),
        })

    return {
        **semantics,
        "reachable": True,
        "log_probability": log_probability,
        "tokens": token_summaries,
        "frame_count": frame_count,
    }


def logmeanexp(log_values):
    """Stable log(mean(exp(values))); all-zero-probability variants stay -inf."""
    values = [float(value) for value in log_values]
    if not values:
        raise ValueError("R41_NONEMPTY_VARIANTS_REQUIRED")
    if any(math.isnan(value) or value == float("inf") for value in values):
        raise ValueError("R41_VALID_LOG_PROBABILITIES_REQUIRED")
    maximum = max(values)
    if maximum == float("-inf"):
        return maximum
    return maximum + math.log(sum(math.exp(value - maximum)
                                  for value in values if value != float("-inf"))) - math.log(len(values))


def log_probability_difference(left, right):
    """Return right-left; None means both hypotheses have exact zero probability."""
    left = float(left)
    right = float(right)
    if math.isnan(left) or math.isnan(right) or left == float("inf") or right == float("inf"):
        raise ValueError("R41_VALID_LOG_PROBABILITIES_REQUIRED")
    if left == float("-inf") and right == float("-inf"):
        return None
    if left == float("-inf"):
        return float("inf")
    if right == float("-inf"):
        return float("-inf")
    return right - left


def sequence_evidence(logits, hypotheses, blank_id):
    """Compute exact whole-input sequence evidence without ranking or decisions.

    hypotheses maps a descriptive name to one or more token-ID variants.
    Variant groups are averaged in probability space via log-mean-exp.
    """
    if not isinstance(hypotheses, dict) or not hypotheses:
        raise ValueError("R41_HYPOTHESIS_GROUPS_REQUIRED")
    rows, frame_count, vocab_size = _validate_logits(logits, blank_id)
    log_probs = _log_softmax(rows)
    output = {}
    for name in sorted(hypotheses):
        if not isinstance(name, str) or not name:
            raise ValueError("R41_HYPOTHESIS_NAME")
        variants = hypotheses[name]
        if not isinstance(variants, (list, tuple)) or not variants:
            raise ValueError("R41_HYPOTHESIS_VARIANTS")
        checked_variants = [_validate_labels(variant, vocab_size, blank_id) for variant in variants]
        scores = [_ctc_log_probability_from_log_probs(log_probs, variant, blank_id)
                  for variant in checked_variants]
        output[name] = {
            "variant_log_probabilities": scores,
            "logmeanexp": logmeanexp(scores),
            "variant_count": len(scores),
            "sequence_lengths": [len(variant) for variant in checked_variants],
            "minimum_frames": [minimum_ctc_frames(variant) for variant in checked_variants],
            "zero_probability_variants": sum(1 for score in scores if score == float("-inf")),
        }
    return {
        "schema": "kws-r41-sequence-evidence-v1",
        "frame_count": frame_count,
        "groups": output,
        "decision": None,
        "threshold": None,
        "training_authority": False,
    }


def pairwise_sequence_contrasts(evidence, pairs, require_equal_lengths=False):
    """Compute general named contrasts without converting them to decisions.

    Equal length alone does not establish a single-token minimal pair. Use
    minimal_pair_sequence_contrast to verify a declared token substitution.
    """
    if not isinstance(evidence, dict) or evidence.get("schema") != "kws-r41-sequence-evidence-v1":
        raise ValueError("R41_SEQUENCE_EVIDENCE_SCHEMA")
    groups = evidence.get("groups")
    if not isinstance(groups, dict):
        raise ValueError("R41_SEQUENCE_EVIDENCE_GROUPS")
    result = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("R41_PAIR_SHAPE")
        left, right = pair
        if left not in groups or right not in groups:
            raise ValueError("R41_PAIR_NAME")
        left_lengths = groups[left]["sequence_lengths"]
        right_lengths = groups[right]["sequence_lengths"]
        if require_equal_lengths and (len(set(left_lengths)) != 1
                                       or len(set(right_lengths)) != 1
                                       or left_lengths[0] != right_lengths[0]):
            raise ValueError("R41_PAIR_LENGTH_MISMATCH")
        left_score = groups[left]["logmeanexp"]
        right_score = groups[right]["logmeanexp"]
        result.append({
            "left": left,
            "right": right,
            "left_logmeanexp": left_score,
            "right_logmeanexp": right_score,
            "right_minus_left": log_probability_difference(left_score, right_score),
            "equal_length": (len(set(left_lengths)) == 1
                             and len(set(right_lengths)) == 1
                             and left_lengths[0] == right_lengths[0]),
        })
    return result


def minimal_pair_sequence_contrast(logits, left_labels, right_labels, blank_id,
                                   *, changed_index, left_token, right_token):
    """Score one declared token substitution against the same acoustic input.

    Both hypotheses must have identical length and differ only at the declared
    index, with the exact declared left/right token IDs. A tokenizer must map
    those IDs to the intended phonemes before calling this function.

    This verifies hypothesis token sequences only. It does not verify that two
    generated waveforms share a voice, seed, request policy or acoustic truth.
    """
    rows, frame_count, vocab_size = _validate_logits(logits, blank_id)
    left_labels = _validate_labels(left_labels, vocab_size, blank_id)
    right_labels = _validate_labels(right_labels, vocab_size, blank_id)
    declared_tokens = _validate_labels([left_token, right_token], vocab_size, blank_id)
    if not left_labels or len(left_labels) != len(right_labels):
        raise ValueError("R41_MINIMAL_PAIR_NONEMPTY_EQUAL_LENGTH")
    if type(changed_index) is not int or not 0 <= changed_index < len(left_labels):
        raise ValueError("R41_MINIMAL_PAIR_INDEX")
    differences = [index for index, (left, right) in enumerate(zip(left_labels, right_labels))
                   if left != right]
    if differences != [changed_index]:
        raise ValueError("R41_MINIMAL_PAIR_SINGLE_DECLARED_SUBSTITUTION")
    if [left_labels[changed_index], right_labels[changed_index]] != declared_tokens:
        raise ValueError("R41_MINIMAL_PAIR_DECLARED_TOKENS")

    log_probs = _log_softmax(rows)
    left_score = _ctc_log_probability_from_log_probs(log_probs, left_labels, blank_id)
    right_score = _ctc_log_probability_from_log_probs(log_probs, right_labels, blank_id)
    return {
        "schema": "kws-r41-minimal-pair-sequence-v1",
        "verification_scope": "hypothesis_token_sequences_only",
        "changed_index": changed_index,
        "left_token": left_token,
        "right_token": right_token,
        "sequence_length": len(left_labels),
        "frame_count": frame_count,
        "left_log_probability": left_score,
        "right_log_probability": right_score,
        "right_minus_left": log_probability_difference(left_score, right_score),
        "decision": None,
        "threshold": None,
        "training_authority": False,
    }
