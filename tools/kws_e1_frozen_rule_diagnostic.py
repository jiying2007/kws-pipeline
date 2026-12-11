"""CPU-only decomposition of the frozen E1 phoneme-evidence gates.

This tool reads saved logits only. It does not run an observer, alter the frozen
classifier, change thresholds, assign speech truth, or grant source qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from itertools import groupby
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
EXPLORATION = ROOT / "research/english_kws_v7/exploration"
sys.path.insert(0, str(EXPLORATION))
import source_evidence as frozen


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def ctc_alignment_occupancy(log_probs: np.ndarray, labels: list[str], target: str) -> dict:
    """Return CTC state-occupancy expectations conditional on an exact target.

    This is a diagnostic over all legal CTC alignments, not a physical phone
    duration estimate and not a replacement for the frozen classifier.
    """
    need = frozen.need
    need(isinstance(log_probs, np.ndarray) and log_probs.ndim == 2
         and 1 <= log_probs.shape[0] <= 3000 and np.isfinite(log_probs).all(),
         "FINITE_LOG_PROBS")
    need(isinstance(target, str) and bool(target), "NONEMPTY_TARGET")
    need(len(labels) == log_probs.shape[1] and sum(not x for x in labels) >= 1,
         "LABELS_AND_BLANKS_MATCH")
    need(all(isinstance(x, str) for x in labels), "STRING_LABELS")

    ended = [[] for _ in range(len(target) + 1)]
    states = [(pos, None) for pos in range(len(target) + 1)]
    for pos in range(len(target) + 1):
        ended[pos].append(pos)
    for token_id, symbol in enumerate(labels):
        if not symbol:
            continue
        for start in range(len(target)):
            if target.startswith(symbol, start):
                end = start + len(symbol)
                ended[end].append(len(states))
                states.append((end, token_id))

    incoming = []
    spans = []
    emits = []
    for state, (pos, token_id) in enumerate(states):
        if token_id is None:
            incoming.append(ended[pos])
            spans.append(None)
            emits.append(len(labels))
        else:
            start = pos - len(labels[token_id])
            incoming.append([state] + [
                previous for previous in ended[start]
                if states[previous][1] != token_id
            ])
            spans.append((start, pos, labels[token_id]))
            emits.append(token_id)

    state_count = len(states)
    pred_width = max(map(len, incoming))
    predecessors = np.full((state_count, pred_width), state_count, dtype=np.intp)
    for state, values in enumerate(incoming):
        predecessors[state, :len(values)] = values

    blank_ids = [i for i, symbol in enumerate(labels) if not symbol]
    emissions = np.empty((len(log_probs), state_count), dtype=np.float64)
    emissions[:, :len(target) + 1] = logsumexp(log_probs[:, blank_ids], axis=1)[:, None]
    for state in range(len(target) + 1, state_count):
        emissions[:, state] = log_probs[:, emits[state]]

    forward = np.full((len(log_probs), state_count), -np.inf, dtype=np.float64)
    previous = np.full(state_count + 1, -np.inf, dtype=np.float64)
    previous[0] = 0.0
    for frame in range(len(log_probs)):
        forward[frame] = logsumexp(previous[predecessors], axis=1) + emissions[frame]
        previous[:state_count] = forward[frame]

    final_states = ended[-1]
    log_mass = float(logsumexp(forward[-1, final_states]))
    need(math.isfinite(log_mass), "TARGET_HAS_NO_CTC_ALIGNMENT")

    outgoing = [[] for _ in range(state_count)]
    for destination, sources in enumerate(incoming):
        for source in sources:
            outgoing[source].append(destination)
    out_width = max(map(len, outgoing))
    successors = np.full((state_count, out_width), state_count, dtype=np.intp)
    for state, values in enumerate(outgoing):
        successors[state, :len(values)] = values

    backward = np.full_like(forward, -np.inf)
    backward[-1, final_states] = 0.0
    for frame in range(len(log_probs) - 2, -1, -1):
        next_values = np.append(backward[frame + 1], -np.inf)
        next_emissions = np.append(emissions[frame + 1], -np.inf)
        backward[frame] = logsumexp(
            next_values[successors] + next_emissions[successors], axis=1
        )

    posterior = np.exp(forward + backward - log_mass)
    frame_mass = posterior.sum(axis=1)
    need(np.all(np.isfinite(frame_mass)) and np.allclose(frame_mass, 1.0, atol=1e-7, rtol=1e-7),
         "CTC_ALIGNMENT_POSTERIOR_MASS")

    expected = {}
    blank_expected = 0.0
    for state, span in enumerate(spans):
        occupancy = float(posterior[:, state].sum())
        if span is None:
            blank_expected += occupancy
        else:
            key = span
            expected[key] = expected.get(key, 0.0) + occupancy

    token_rows = [
        {"target_start": start, "target_end": end, "token": token,
         "expected_frames": value}
        for (start, end, token), value in sorted(expected.items())
    ]
    nonblank_expected = sum(row["expected_frames"] for row in token_rows)
    need(abs(nonblank_expected + blank_expected - len(log_probs)) <= 1e-6,
         "CTC_EXPECTED_FRAME_CONSERVATION")
    return {
        "conditional_target_log_mass": log_mass,
        "expected_nonblank_frames": nonblank_expected,
        "expected_blank_frames": blank_expected,
        "expected_token_occupancy": token_rows,
        "interpretation": "CTC conditional alignment occupancy; not physical phone duration",
    }


def diagnose_logits(logits: np.ndarray, vocab: dict, rules: dict,
                    requested_condition: str | None = None) -> dict:
    """Explain which existing gates pass/fail without changing their verdict."""
    frozen.validate_rules(rules)
    need = frozen.need
    need(isinstance(logits, np.ndarray) and logits.ndim == 2
         and 1 <= logits.shape[0] <= 3000 and np.isfinite(logits).all(),
         "FINITE_TWO_DIMENSIONAL_LOGITS")
    need(set(vocab.values()) == set(range(len(vocab))) and len(vocab) == logits.shape[1],
         "CONTIGUOUS_VOCAB_MATCH")
    labels = [None] * len(vocab)
    for symbol, index in vocab.items():
        labels[index] = "" if index in (0, 1, 2, 3) else frozen.normalize(symbol)

    work = logits.astype(np.float64)
    lp = work - logsumexp(work, axis=1, keepdims=True)
    path = lp.argmax(axis=1)
    units, probabilities, lengths = [], [], []
    start = 0
    for index, occurrences in groupby(path):
        end = start + sum(1 for _ in occurrences)
        if labels[index]:
            units.append(labels[index])
            probabilities.append(float(np.exp(lp[start:end, index]).mean()))
            lengths.append(end - start)
        start = end
    greedy = "".join(units)
    owners = frozen.validate_rules(rules)
    winner = owners.get(greedy)
    threshold = rules["thresholds"]
    open_phones = rules["open_phones"]
    registered_conditions = set(frozen.PHONES) | set(open_phones)
    need(requested_condition is None or requested_condition in registered_conditions,
         "REGISTERED_REQUESTED_CONDITION")

    gates = {
        "registered_greedy_sequence": winner is not None,
        "sequence_logp_per_frame": False,
        "competitor_margin_per_frame": False,
        "minimum_phone_posterior": False,
        "minimum_phone_frames": False,
    }
    own = margin = None
    if winner is not None and probabilities:
        own = frozen.exact_logp(lp, labels, greedy) / len(lp)
        competitors = [
            frozen.exact_logp(lp, labels, phones) / len(lp)
            for label, phones in frozen.PHONES.items() if label != winner
        ]
        margin = own - max(competitors)
        gates["sequence_logp_per_frame"] = own >= threshold["min_logp_per_frame"]
        gates["competitor_margin_per_frame"] = margin >= threshold["min_margin_per_frame"]
        gates["minimum_phone_posterior"] = min(probabilities) >= threshold["min_phone_posterior"]
        gates["minimum_phone_frames"] = min(lengths) >= threshold["min_phone_frames"]

    analysis_condition = requested_condition or (winner if winner in registered_conditions else None)
    analysis_targets = []
    if analysis_condition is not None:
        variants = ([frozen.PHONES[analysis_condition]] if analysis_condition in frozen.PHONES
                    else open_phones[analysis_condition])
        all_registered = [
            (condition, target)
            for condition, targets in {
                **{name: [phones] for name, phones in frozen.PHONES.items()},
                **open_phones,
            }.items()
            for target in targets
        ]
        for variant_index, target in enumerate(variants):
            target_mass = frozen.exact_logp(lp, labels, target)
            if not math.isfinite(target_mass):
                analysis_targets.append({
                    "variant_index": variant_index,
                    "target_phones": target,
                    "alignment_status": "no_legal_ctc_alignment",
                    "target_logp_per_frame": None,
                    "target_margin_per_frame": None,
                    "ctc_alignment_occupancy": None,
                })
                continue
            target_logp = target_mass / len(lp)
            alternatives = [
                frozen.exact_logp(lp, labels, other) / len(lp)
                for condition, other in all_registered if other != target
            ]
            target_margin = target_logp - max(alternatives)
            analysis_targets.append({
                "variant_index": variant_index,
                "target_phones": target,
                "alignment_status": "computed",
                "target_logp_per_frame": target_logp,
                "target_margin_per_frame": target_margin,
                "ctc_alignment_occupancy": ctc_alignment_occupancy(lp, labels, target),
            })
    single_target = analysis_targets[0] if len(analysis_targets) == 1 else None
    analysis_logp = single_target["target_logp_per_frame"] if single_target else None
    analysis_margin = single_target["target_margin_per_frame"] if single_target else None
    alignment = single_target["ctc_alignment_occupancy"] if single_target else None

    original = frozen.classify_logits(logits, vocab, rules)
    passes = all(gates.values())
    need((winner if passes else None) == original["decision"],
         "DIAGNOSTIC_MUST_PRESERVE_FROZEN_DECISION")
    failures = [name for name, passed in gates.items() if not passed]
    return {
        "schema": "kws-e1-frozen-rule-diagnostic-v1",
        "diagnostic_only": True,
        "decision": original["decision"],
        "decision_preserved": True,
        "condition_id": winner,
        "analysis_condition_id": analysis_condition,
        "analysis_target_logp_per_frame": analysis_logp,
        "analysis_target_margin_per_frame": analysis_margin,
        "analysis_targets": analysis_targets,
        "frames": int(len(lp)),
        "greedy_phone_run_count": len(units),
        "minimum_phone_posterior": min(probabilities) if probabilities else None,
        "minimum_phone_frames": min(lengths) if lengths else None,
        "sequence_logp_per_frame": own,
        "competitor_margin_per_frame": margin,
        "ctc_alignment_occupancy": alignment,
        "gates": gates,
        "failure_reasons": failures,
        "encoder_evidence_count": 1,
        "speech_evidence_status": original["evidence_status"],
        "source_qualification": False,
        "training_authority": False,
        "promotion_allowed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", type=Path, required=True)
    parser.add_argument("--logits-sha256", required=True)
    parser.add_argument("--rules-sha256", required=True,
                        help="exact rules SHA from the frozen E1 registration")
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--condition-id", choices=sorted(frozen.PHONES),
                        help="requested corpus condition for diagnostic-only target alignment")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.logits, args.vocab, args.rules, args.output):
        frozen.need(path.is_absolute(), "ABSOLUTE_PATH_REQUIRED")
    raw = args.logits.read_bytes()
    frozen.need(_sha(raw) == args.logits_sha256, "LOGITS_SHA256_MISMATCH")
    vocab_raw, rules_raw = args.vocab.read_bytes(), args.rules.read_bytes()
    frozen.need(_sha(rules_raw) == args.rules_sha256, "RULES_SHA256_MISMATCH")
    vocab = json.loads(vocab_raw)
    rules = json.loads(rules_raw)
    frozen.need(_sha(vocab_raw) == rules["vocab_sha256"], "VOCAB_SHA256_MISMATCH")
    frozen.need(type(args.frames) is int and 1 <= args.frames <= 3000, "FRAME_COUNT")
    frozen.need(len(raw) == args.frames * len(vocab) * 4, "LOGITS_BYTE_GEOMETRY")
    logits = np.frombuffer(raw, dtype="<f4").reshape(args.frames, len(vocab))
    result = diagnose_logits(logits, vocab, rules, requested_condition=args.condition_id)
    result["inputs"] = {
        "logits_sha256": _sha(raw),
        "logits_bytes": len(raw),
        "vocab_sha256": _sha(vocab_raw),
        "rules_sha256": _sha(rules_raw),
    }
    with args.output.open("xb") as stream:
        stream.write((json.dumps(result, sort_keys=True, ensure_ascii=False,
                                 allow_nan=False, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
