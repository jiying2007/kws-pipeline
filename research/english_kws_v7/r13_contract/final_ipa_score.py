"""Frozen waveform-only classifier for synthetic pronunciation research."""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp


HERE = Path(__file__).resolve().parent
REGISTRY = HERE / "final_ipa_protocol.json"
EXACT_CTC = HERE.parent / "research/synthetic-controls-v7/phone-evidence/ctc_phone_evidence.py"
spec = importlib.util.spec_from_file_location("frozen_exact_ctc", EXACT_CTC)
ctc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctc)
P = json.loads(REGISTRY.read_bytes())
NAMED = tuple(P["phones"])
OPEN = tuple(P["open"])
TARGETS = ("MERO", "VOSEN")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
        return h.hexdigest()


def object_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def scorer_hash():
    files = [REGISTRY, EXACT_CTC, Path(__file__), HERE / "final_ipa_evaluate.py"]
    return object_hash({path.name: file_hash(path) for path in files})


def normalized(value):
    return value.translate(str.maketrans(P["normalize"]))


def vocabulary(path):
    require(file_hash(path) == P["vocab_sha256"], "unregistered phoneme vocabulary")
    vocab = json.loads(path.read_bytes())
    require(len(vocab) == 392 and set(vocab.values()) == set(range(len(vocab))), "token IDs")
    tokens = sorted(vocab, key=vocab.get)
    labels = ["" if i in P["silent_ids"] else normalized(tok) for i, tok in enumerate(tokens)]
    return tokens, labels


def registered_strings(open_phones):
    """Reverse lookup; each normalized utterance has exactly one owner."""
    owners = {}
    for group, values in list(open_phones.items()) + [(k, [v]) for k, v in P["phones"].items()]:
        require(isinstance(values, list) and bool(values), "empty speech registration")
        for pronunciation in values:
            symbol = normalized(pronunciation)
            require(bool(symbol) and owners.setdefault(symbol, group) == group,
                    "overlapping registered pronunciations")
    return owners


def acoustic_features(logits, labels, open_phones):
    """No generation intent, engine, row ID, ASR output or desired class is accepted."""
    logits = np.asarray(logits, dtype=np.float64)
    require(logits.ndim == 2 and logits.shape[1] == len(labels) and
            logits.shape[0] > 0 and np.isfinite(logits).all(), "invalid native logit matrix")
    owners = registered_strings(open_phones)
    lp = logits - logsumexp(logits, axis=1, keepdims=True)
    path = np.argmax(lp, axis=1)
    logs = {key: ctc.exact_logp(lp, labels, normalized(val))
            for key, val in P["phones"].items()}
    union = float(logsumexp(list(logs.values())))
    require(union <= 1e-9, "named sets must be disjoint")
    outside = float(-math.expm1(min(0.0, union)))
    best = max(NAMED, key=logs.get)
    n = len(lp)
    # Decode first. Locate the name only after a freely decoded full prefix.
    spans = []
    units = []
    t = 0
    for token, occurrences in itertools.groupby(path):
        end = t + sum(1 for _ in occurrences)
        if labels[token]:
            start = sum(map(len, units))
            units.append(labels[token])
            spans.append((start, start + len(labels[token]), np.exp(lp[t:end, token])))
        t = end
    greedy = "".join(units)
    prefix = P["prefix"]
    intended = P["phones"][best]
    start = len(prefix)
    local = [(a, b, values) for a, b, values in spans if b > start]
    local_p = key_p = 0.0
    key_frames = 0
    if greedy.startswith(prefix) and local:
        local_p = float(np.concatenate([x[2] for x in local]).mean())
        key_scores, lengths = [], []
        for index in P["key_name_offsets"][best]:
            pos = start + index
            if greedy[pos:pos + 1] != intended[pos:pos + 1]:
                break
            values = next(x[2] for x in local if x[0] <= pos < x[1])
            key_scores.append(float(values.mean()))
            lengths.append(len(values))
        else:
            key_p, key_frames = min(key_scores), min(lengths)
    best_logp = logs[best]
    runner_up = max(v for k, v in logs.items() if k != best)
    margin = (best_logp - runner_up) / n if math.isfinite(best_logp) else -math.inf
    open_id = owners.get(greedy)
    if open_id in NAMED or not spans or np.concatenate([s[2] for s in spans]).mean() < P["min_open_greedy_posterior"]:
        open_id = None
    return {"winner": best, "frames": n, "named_log_probabilities": logs,
            "free_segments": greedy, "whole": best_logp / n, "margin": margin,
            "local": local_p, "key": key_p, "key_frames": key_frames,
            "open_id": open_id, "unlisted_mass": outside}


def grid():
    order = P["grid_order"]
    return [dict(zip(order, values)) for values in itertools.product(*(P["grid"][k] for k in order))]


def decide(features, thresholds):
    named = (features["whole"] >= thresholds["min_whole_logp_per_frame"] and
             features["margin"] >= thresholds["min_margin_per_frame"] and
             features["local"] >= thresholds["min_local_posterior"] and
             features["key"] >= thresholds["min_key_posterior"] and
             features["key_frames"] >= thresholds["min_key_frames"])
    if named and features["open_id"] is None:
        return features["winner"], None
    if not named and features["open_id"] is not None:
        return "OTHER", features["open_id"]
    return "UNKNOWN", None


def fit_grid(design, features):
    engines = {r["engine"] for r in design["rows"]}
    counts = {"grid_combinations": 0, "zero_false_accept_combinations": 0,
              "positive_worst_engine_combinations": 0, "best_worst_engine_named_support": 0}
    best = None
    for thresholds in grid():
        counts["grid_combinations"] += 1
        correct = dict.fromkeys(engines, 0)
        for row, item in zip(design["rows"], features, strict=True):
            actual, _ = decide(item, thresholds)
            if actual in NAMED:
                if actual != row["condition_id"]:
                    break
                correct[row["engine"]] += 1
        else:
            counts["zero_false_accept_combinations"] += 1
            worst = min(correct.values())
            if worst > 0:
                counts["positive_worst_engine_combinations"] += 1
            if worst > counts["best_worst_engine_named_support"]:
                counts["best_worst_engine_named_support"] = worst
                best = thresholds
    return best, counts
