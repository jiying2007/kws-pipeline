"""CPU-only decomposition of the frozen E1 phoneme-evidence gates.

This tool reads saved logits only. It does not run an observer, alter the frozen
classifier, change thresholds, assign speech truth, or grant source qualification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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


def diagnose_logits(logits: np.ndarray, vocab: dict, rules: dict) -> dict:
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
        "frames": int(len(lp)),
        "greedy_phone_run_count": len(units),
        "minimum_phone_posterior": min(probabilities) if probabilities else None,
        "minimum_phone_frames": min(lengths) if lengths else None,
        "sequence_logp_per_frame": own,
        "competitor_margin_per_frame": margin,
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
    result = diagnose_logits(logits, vocab, rules)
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
