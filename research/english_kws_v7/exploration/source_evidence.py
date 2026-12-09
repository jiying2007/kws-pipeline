"""Recompute machine-silver evidence from native phoneme logits, never ASR spelling.

Free CTC decoding and exact-string mass are correlated views of ONE encoder.
The other three native observers are required for capture completeness, not votes.
This module emits only a new synthetic-research source identity.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import itertools
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (CANDIDATES, CONDITIONS, PROVIDERS, canonical, digest, is_digest,
                    member, need, object_hash, read_json, verify_lineage, write_once)

PHONES = {"MERO": "heɪmɛroʊ", "VOSEN": "heɪvoʊsən", "MIRO": "heɪmiroʊ",
          "NERO": "heɪnɛroʊ", "MEMO": "heɪmɛmoʊ", "BOSEN_S": "heɪboʊsən",
          "BOSEN_Z": "heɪboʊzən", "VOZEN": "heɪvoʊzən"}


def normalize(text):
    return text.translate(str.maketrans({"ˈ": "", "ˌ": "", "/": "", ".": "", " ": "", "ɹ": "r"}))


def exact_logp(log_probs, labels, target):
    """Sum every raw-ID CTC path for a normalized string, retaining token aliases.

    Reuses the algorithm in kws-data d8375ba research/synthetic-controls-v7/
    phone-evidence/ctc_phone_evidence.py. Empty special IDs reset raw-ID repeats.
    """
    ended = [[] for _ in range(len(target) + 1)]
    states = [(pos, None) for pos in range(len(target) + 1)]
    for pos in range(len(target) + 1):
        ended[pos].append(pos)
    silent = []
    for idx, symbol in enumerate(labels):
        if not symbol:
            silent.append(idx)
            continue
        for start in range(len(target)):
            if target.startswith(symbol, start):
                end = start + len(symbol)
                ended[end].append(len(states))
                states.append((end, idx))
    need(silent, "CTC_BLANK_REQUIRED")
    incoming, emits = [], []
    for state, (pos, idx) in enumerate(states):
        if idx is None:
            incoming.append(ended[pos])
            emits.append(len(labels))
        else:
            start = pos - len(labels[idx])
            incoming.append([state] + [j for j in ended[start] if states[j][1] != idx])
            emits.append(idx)
    n = len(states)
    predecessors = np.full((n, max(map(len, incoming))), n, dtype=np.intp)
    for j, values in enumerate(incoming):
        predecessors[j, :len(values)] = values
    mass = np.full(n + 1, -np.inf)
    mass[0] = 0.0
    for frame in log_probs:
        emission = np.append(frame, logsumexp(frame[silent]))
        mass[:n] = logsumexp(mass[predecessors], axis=1) + emission[emits]
    return float(logsumexp(mass[ended[-1]]))


def validate_rules(rules):
    need(rules.get("schema") == "kws-exploration-acoustic-rule-v1", "EVIDENCE_RULE_SCHEMA")
    expected_code = {name: digest((HERE / name).read_bytes()) for name in ("source_evidence.py", "common.py")}
    need(rules.get("evaluator_sha256") == expected_code, "FROZEN_ACOUSTIC_EVALUATOR_CODE")
    need(rules.get("phones") == PHONES and rules.get("asr_use") == "diagnostic_only",
         "FROZEN_PHONES_AND_ASR_DIAGNOSTIC")
    need(rules.get("human_gold") is False and rules.get("promotion_allowed") is False,
         "SYNTHETIC_MACHINE_SILVER_ONLY")
    models = rules.get("observer_model_identity_sha256", {})
    need(set(models) == set(PROVIDERS) and all(is_digest(v) for v in models.values()),
         "PINNED_FOUR_OBSERVER_IDENTITIES")
    need(is_digest(rules.get("vocab_sha256")), "PINNED_PHONEME_VOCAB")
    thresholds = rules.get("thresholds", {})
    need(set(thresholds) == {"min_logp_per_frame", "min_margin_per_frame", "min_phone_posterior", "min_phone_frames"},
         "EXACT_EVIDENCE_THRESHOLD_FIELDS")
    need(all(type(v) in (int, float) and math.isfinite(v) for v in thresholds.values()), "FINITE_THRESHOLDS")
    need(-10 <= thresholds["min_logp_per_frame"] <= 0
         and 0 < thresholds["min_margin_per_frame"] <= 10
         and .5 <= thresholds["min_phone_posterior"] <= 1
         and type(thresholds["min_phone_frames"]) is int and 1 <= thresholds["min_phone_frames"] <= 10,
         "CONSERVATIVE_EVIDENCE_THRESHOLDS")
    opens = rules.get("open_phones")
    need(isinstance(opens, dict) and set(opens) == set(CONDITIONS) - set(PHONES), "FOUR_OPEN_REGISTRATIONS")
    owners = dict((value, key) for key, value in PHONES.items())
    for condition, strings in opens.items():
        need(isinstance(strings, list) and strings, "REGISTERED_OPEN_PHONES")
        for value in strings:
            need(isinstance(value, str) and value == normalize(value) and value
                 and value not in owners and not any(PHONES[c] in value for c in CANDIDATES),
                 "OPEN_PHONES_CONFLICT_OR_TARGET_SUBSTRING")
            owners[value] = condition
    return owners


def classify_logits(logits, vocab, rules):
    owners = validate_rules(rules)
    need(set(vocab.values()) == set(range(len(vocab))) and len(vocab) >= 5, "CONTIGUOUS_VOCAB")
    labels = [None] * len(vocab)
    for symbol, index in vocab.items():
        labels[index] = "" if index in (0, 1, 2, 3) else normalize(symbol)
    need(logits.ndim == 2 and logits.shape[1] == len(labels) and 1 <= len(logits) <= 3000
         and np.isfinite(logits).all(), "FINITE_NATIVE_LOGITS")
    lp = logits.astype(np.float64) - logsumexp(logits.astype(np.float64), axis=1, keepdims=True)
    path = lp.argmax(axis=1)
    units, probabilities, lengths = [], [], []
    start = 0
    for index, occurrences in itertools.groupby(path):
        end = start + sum(1 for _ in occurrences)
        if labels[index]:
            units.append(labels[index])
            probabilities.append(float(np.exp(lp[start:end, index]).mean()))
            lengths.append(end - start)
        start = end
    greedy = "".join(units)
    winner = owners.get(greedy)
    decision = None
    if winner is not None and probabilities:
        own = exact_logp(lp, labels, greedy) / len(lp)
        competitors = [exact_logp(lp, labels, phones) / len(lp)
                       for label, phones in PHONES.items() if label != winner]
        margin = own - max(competitors)
        threshold = rules["thresholds"]
        if (own >= threshold["min_logp_per_frame"] and margin >= threshold["min_margin_per_frame"]
                and min(probabilities) >= threshold["min_phone_posterior"]
                and min(lengths) >= threshold["min_phone_frames"]):
            decision = winner
    states = {c: ("UNKNOWN" if decision is None else
                  "SUPPORTED_TARGET" if decision == c else "SUPPORTED_NON_TARGET") for c in CANDIDATES}
    return {"decision": decision, "evidence_status": states,
            "encoder_evidence_count": 1, "asr_used_for_label": False}


def pcm_from_wav(raw):
    with wave.open(io.BytesIO(raw), "rb") as handle:
        need(handle.getnchannels() == 1 and handle.getsampwidth() == 2
             and handle.getframerate() == 16000 and handle.getcomptype() == "NONE", "PCM16_MONO_16K")
        count = handle.getnframes()
        need(6400 <= count <= 16 * 16000, "SOURCE_DURATION_RANGE")
        pcm = handle.readframes(count)
    need(len(pcm) == count * 2, "COMPLETE_PCM")
    return pcm


def generation_inventory(root, corpus, rules):
    """Bind metadata to the complete pre-generation roster and actual controller."""
    sys.path.insert(0, str(HERE.parent / "paired_source"))
    import e1_experiment
    references = corpus.get("generation_plans")
    need(isinstance(references, dict) and references, "REGISTERED_GENERATION_PLANS_REQUIRED")
    inventory = {}
    for plan_sha, reference in references.items():
        raw = member(root, reference["path"], plan_sha)
        plan = json.loads(raw)
        e1_experiment.validate_plan(plan)
        need(plan["evidence_rule_sha256"] == object_hash(rules), "RULE_NOT_FROZEN_BEFORE_GENERATION")
        folder = Path(root) / reference["output_dir"]
        need(not Path(reference["output_dir"]).is_absolute()
             and ".." not in Path(reference["output_dir"]).parts
             and folder.is_dir() and folder.resolve().is_relative_to(Path(root).resolve()),
             "REGULAR_GENERATION_OUTPUT_DIRECTORY")
        families = {r["runtime_id"]: r["engine_family"] for r in plan["config"]["runtimes"]}
        for planned in plan["rows"]:
            key = (plan_sha, planned["row_id"])
            need(key not in inventory, "DUPLICATE_GENERATION_ROW")
            inventory[key] = (plan, folder, planned, families[planned["runtime_id"]])
    for row in corpus["rows"]:
        key = (row.get("generation_plan_sha256"), row["row_id"])
        need(key in inventory, "ROW_NOT_IN_GENERATION_PLAN")
        _, _, planned, family = inventory[key]
        need(all(row[k] == planned[k] for k in ("source_id", "condition_id", "ancestor_ids"))
             and row["engine_family"] == family, "GENERATION_METADATA_CHANGED")
    return inventory


def row_evidence(root, row, rules):
    """All caller-provided labels are ignored; native logits are recalculated."""
    wav = member(root, row["wav_path"], row["wav_sha256"], 1024 * 1024)
    pcm = pcm_from_wav(wav)
    need(digest(pcm) == row["pcm_sha256"], "PCM_BINDING")
    generation = json.loads(member(root, row["generation_receipt_path"], row["generation_receipt_sha256"]))
    need(generation.get("schema") == "kws-e1-source-receipt-v1" and generation.get("verified") is True
         and generation.get("observer_pcm_sha256") == row["pcm_sha256"]
         and generation.get("observer_wav_sha256") == row["wav_sha256"]
         and generation.get("evidence_rule_sha256") == object_hash(rules), "REAL_GENERATION_RECEIPT")
    actual = member(root, row["actual_request_path"], generation.get("actual_request_sha256"))
    need(isinstance(json.loads(actual), dict), "ACTUAL_REQUEST")
    observations = row.get("observations", {})
    need(set(observations) == set(PROVIDERS), "FOUR_COMPLETE_OBSERVER_RECEIPTS")
    phone = None
    for provider in PROVIDERS:
        reference = observations[provider]
        returned = json.loads(member(root, reference["path"], reference["sha256"]))
        need(returned.get("schema") == "kws-e1-observer-return-v1" and returned.get("provider") == provider
             and returned.get("status") == "returned" and returned.get("pcm_sha256") == row["pcm_sha256"]
             and returned.get("model_identity_sha256") == rules["observer_model_identity_sha256"][provider]
             and returned.get("target_prompt_supplied") is False, "NATIVE_OBSERVER_IDENTITY")
        request = json.loads(member(root, returned["request_path"], returned["request_sha256"]))
        need(request.get("pcm_sha256") == row["pcm_sha256"] and request.get("provider") == provider
             and request.get("target_prompt_supplied") is False, "SAME_PCM_UNPROMPTED_REQUEST")
        member(root, returned["native_return_path"], returned["native_return_sha256"])
        if provider == "phoneme":
            phone = returned
    vocab_raw = member(root, phone["vocab_path"], rules["vocab_sha256"])
    vocab = json.loads(vocab_raw)
    raw = member(root, phone["logits_path"], phone["logits_sha256"], 16 * 1024 * 1024)
    need(len(raw) % (4 * len(vocab)) == 0, "RAW_F32_LOGIT_GEOMETRY")
    logits = np.frombuffer(raw, dtype="<f4").reshape(-1, len(vocab))
    need(list(logits.shape) == phone.get("logits_shape"), "NATIVE_LOGIT_SHAPE")
    return classify_logits(logits, vocab, rules)


def confirmation_gate(rows, results):
    need(len(rows) == 288 and len({r["row_id"] for r in rows}) == 288, "E1B_288_PLANNED_ROWS")
    engines = sorted({row["engine_family"] for row in rows})
    need(len(engines) == 2 and all(row["role"] == "confirmation" for row in rows), "E1B_TWO_ENGINE_CONFIRMATION")
    for engine in engines:
        group = [r for r in rows if r["engine_family"] == engine]
        need(len({r["source_id"] for r in group}) == 6
             and set(Counter((r["source_id"], r["condition_id"]) for r in group).values()) == {2},
             "E1B_SIX_SOURCES_TWELVE_CONDITIONS_TWO_REPLICATES")
    reports = {}
    for candidate in CANDIDATES:
        passed = True
        cells = []
        for condition in CONDITIONS:
            items = [r for r in rows if r["condition_id"] == condition]
            need(len(items) == 24, "E1B_FIXED_CONDITION_DENOMINATOR")
            expected = "SUPPORTED_TARGET" if condition == candidate else "SUPPORTED_NON_TARGET"
            supported = sum(results[r["row_id"]]["evidence_status"][candidate] == expected
                            and results[r["row_id"]].get("decision") == condition for r in items)
            false_target = sum(results[r["row_id"]]["evidence_status"][candidate] == "SUPPORTED_TARGET"
                               for r in items) if condition != candidate else 0
            engine_counts = {e: sum(results[r["row_id"]]["evidence_status"][candidate] == expected
                                    and results[r["row_id"]].get("decision") == condition
                                    for r in items if r["engine_family"] == e) for e in engines}
            ok = supported >= (22 if condition == candidate else 20) and not false_target
            ok = ok and min(engine_counts.values()) >= (11 if condition == candidate else 10)
            passed = passed and ok
            cells.append({"condition": condition, "planned": 24, "supported": supported,
                          "false_target": false_target, "by_engine": engine_counts, "passed": ok})
        reports[candidate] = {"passed": bool(passed), "cells": cells}
    return {"passed": all(r["passed"] for r in reports.values()), "candidates": reports}


def evaluate_corpus(root, corpus, rules):
    need(corpus.get("schema") == "kws-exploration-corpus-v1" and corpus.get("evidence_rule_sha256") == object_hash(rules),
         "CORPUS_RULE_BINDING")
    validate_rules(rules)
    rows = corpus["rows"]
    verify_lineage(rows)
    inventory = generation_inventory(root, corpus, rules)
    results = {}
    for row in rows:
        try:
            import e1_experiment
            plan_sha = row["generation_plan_sha256"]
            plan, folder, _, _ = inventory[(plan_sha, row["row_id"])]
            recomputed = e1_experiment.verify_receipt(plan, plan_sha, folder, row["row_id"])
            supplied = json.loads(member(root, row["generation_receipt_path"], row["generation_receipt_sha256"]))
            need(recomputed == supplied, "GENERATION_RECEIPT_CANNOT_BE_RECOMPUTED")
            results[row["row_id"]] = row_evidence(root, row, rules)
        except (ValueError, OSError, KeyError, TypeError, wave.Error) as exc:
            results[row["row_id"]] = {"decision": None, "evidence_status": {c: "UNKNOWN" for c in CANDIDATES},
                                       "failure_reason": type(exc).__name__ + ":" + str(exc)}
    return results


def qualify(root, corpus, rules):
    inventory = generation_inventory(root, corpus, rules)
    plans = {key[0] for key in inventory}
    need(len(plans) == 1 and len(inventory) == 288
         and all(value[0]["stage"] == "E1-B" for value in inventory.values())
         and {key[1] for key in inventory} == {r["row_id"] for r in corpus["rows"]},
         "COMPLETE_NEW_E1B_CONFIRMATION_PLAN_REQUIRED")
    results = evaluate_corpus(root, corpus, rules)
    gate = confirmation_gate(corpus["rows"], results)
    value = {"schema": "kws-exploration-source-qualification-v1", "study_id": corpus["study_id"],
             "corpus_sha256": object_hash(corpus), "evidence_rule_sha256": object_hash(rules),
             "results_sha256": object_hash(results), **gate, "promotion_allowed": False,
             "old_g1_modified": False, "human_gold": False}
    value["qualification_id"] = object_hash(value)
    return value, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    qualification, results = qualify(args.root, read_json(args.corpus), read_json(args.rules))
    args.output.mkdir(exist_ok=False)
    write_once(args.output / "RESULTS.private.json", results)
    write_once(args.output / "QUALIFICATION.json", qualification)
    print(json.dumps({"passed": qualification["passed"], "qualification_id": qualification["qualification_id"],
                      "promotion_allowed": False}))
    return 0 if qualification["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
