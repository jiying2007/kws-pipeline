"""Rescore a frozen QIVW/R1 pair without treating partial natural exposure as a pass."""

import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from tools.statistical_bounds import _poisson_cdf, poisson_rate_upper, wilson_upper

from .pcr02_field_pair import _delivery_slots, _match_stream, stream_targets, validate_delivery
from .pcr02_qivw_pair import LIBRARY, RESOURCE, unique_keys


WORDS = (1, 2)
ARMS = ("qivw", "r1")
SAMPLES_PER_HOUR = 16000 * 3600


def digest(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"invalid {label} digest")
    return value


def events(row, arm, samples, packet_samples):
    result = row[arm]
    if result is None:
        return None
    if not isinstance(result, list):
        raise ValueError("events must be a list or null for missing execution")
    previous = 0
    for event in result:
        if (not isinstance(event, list) or len(event) != 2 or type(event[0]) is not int
                or event[0] not in WORDS or type(event[1]) is not int
                or not 0 < event[1] <= samples or event[1] < previous):
            raise ValueError("invalid word or noncausal delivery clock")
        previous = event[1]
    validate_delivery([event[1] for event in result], len(result), samples, packet_samples=packet_samples)
    return result


def reported_spans(row, arm, replay):
    spans = row.get(f"{arm}_spans")
    if spans is None:
        return None
    if replay is None or not isinstance(spans, list) or len(spans) != len(replay):
        raise ValueError(f"{arm} reported spans must align with all callback rows")
    for callback, span in zip(replay, spans):
        if (not isinstance(span, list) or len(span) != 4 or any(type(v) is not int for v in span)
                or span[:2] != callback or not 0 <= span[2] < span[3] <= callback[1]):
            raise ValueError(f"invalid {arm} reported span or callback identity")
    return spans


def scoped_singles(targets, replay, spans, strict):
    counts = {word: Counter() for word in WORDS}
    disjoint = []
    by_slot = {}
    if spans is None:
        for slot in strict:
            counts[targets[slot][0]]["unreported"] += 1
        return counts, disjoint, by_slot
    for index, slot in enumerate(_delivery_slots(targets, (end for _, end in replay))):
        if slot not in strict:
            continue
        word, start, end = targets[slot]
        _, delivery, lo, hi = spans[index]
        by_slot[slot] = [lo, hi]
        if lo < end and hi > start:
            counts[word]["overlapping"] += 1
        else:
            counts[word]["disjoint"] += 1
            disjoint.append(dict(target=slot, word=word, label_span=[start, end], reported_span=[lo, hi],
                                 delivery_sample=delivery))
    return counts, disjoint, by_slot


def span_assignment_sensitivity(targets, spans, strict):
    """Compare delivery slots with label-independent maximum span overlap."""
    target_ends = [end for _, _, end in targets]
    counts = Counter()
    by_word = {word: Counter() for word in WORDS}
    for word, _, _ in targets:
        by_word[word]["targets_with_spans"] += 1
    matched, contested = Counter(), set()
    delivery_slots = _delivery_slots(targets, (delivery for _, delivery, _, _ in spans))
    for (word, delivery, lo, hi), delivery_slot in zip(spans, delivery_slots):
        if delivery_slot in strict:
            _, start, end = targets[delivery_slot]
            metrics = by_word[word]
            if 2 * max(0, min(end, hi) - max(start, lo)) >= min(end - start, hi - lo):
                metrics["delivery_single_half_shorter_overlap"] += 1
            if delivery < end - 3200:
                metrics["delivery_single_over_200ms_before_label_end"] += 1

        slot, best, tied = None, 0, False
        for i in range(bisect_right(target_ends, lo), len(targets)):
            _, start, end = targets[i]
            if start >= hi:
                break
            common = min(end, hi) - max(start, lo)
            if common > best:
                slot, best, tied = i, common, False
            elif common == best:
                tied = True
        if slot is None or tied:
            counts["tied_overlap" if tied else "no_overlap"] += 1
            continue
        if delivery_slot is None:
            counts["from_outside"] += 1
        elif slot != delivery_slot:
            counts["to_earlier_target" if slot < delivery_slot else "to_later_target"] += 1
        wanted, start, end = targets[slot]
        if word != wanted or 2 * best < min(end - start, hi - lo):
            contested.add(slot)
        else:
            matched[slot] += 1
    for i, n in matched.items():
        if n == 1 and i not in contested:
            by_word[targets[i][0]]["max_overlap_correct_single"] += 1
    return counts, by_word


def delivery_summary(offsets):
    """Summarize signed delivery offsets on the 16 kHz PCM clock."""
    if not offsets:
        return dict(count=0, p50=None, p95=None)
    ordered = sorted(offsets)
    count = len(ordered)
    return dict(count=count, p50=ordered[(count * 50 - 1) // 100] / 16,
                p95=ordered[(count * 95 - 1) // 100] / 16)


def rate_interval(count, hours, confidence):
    low, high = 0.0, float(count)
    # Find the mean at which P(X >= observed) equals alpha.
    if count:
        for _ in range(80):
            middle = (low + high) / 2
            if _poisson_cdf(count - 1, middle) > confidence:
                low = middle
            else:
                high = middle
    return [low / hours, poisson_rate_upper(count, hours, confidence)]


def sealed_speakers(receipt, manifest):
    """Bind source and human review metadata to a separately frozen cohort."""
    if manifest is None:
        return None
    if receipt["scope"] != "sealed" or hashlib.sha256(manifest).hexdigest() != receipt["seal_sha256"]:
        raise ValueError("sealed cohort manifest does not match the receipt")
    seal = json.loads(manifest, object_pairs_hook=unique_keys)
    if seal["schema"] != "pcr02-r1-sealed-cohort-v1":
        raise ValueError("unknown sealed cohort manifest schema")
    expected = {row["pcm_sha256"]: row for row in receipt["recordings"]}
    seen_pcm, seen_sources, speakers = set(), set(), {}
    common = {"kind", "pcm_sha256", "samples", "source_sha256", "targets"}
    for row in seal["recordings"]:
        pcm = digest(row["pcm_sha256"], "sealed PCM")
        source = digest(row["source_sha256"], "sealed source")
        if pcm in seen_pcm or source in seen_sources:
            raise ValueError("duplicate sealed PCM or original recording")
        if row["kind"] == "positive":
            fields = common | {"labels_sha256"}
            targets = stream_targets(row["targets"], row["samples"])
            group = row["speaker_sha256"]
            if not isinstance(group, list) or len(group) != len(targets):
                raise ValueError("sealed positive targets require one speaker digest each")
            speakers[pcm] = [digest(key, "sealed speaker") for key in group]
            digest(row["labels_sha256"], "sealed positive labels")
            manifest_fields = fields | {"speaker_sha256"}
        elif row["kind"] == "natural":
            fields = common | {"negative_review_sha256"}
            digest(row["negative_review_sha256"], "sealed natural review")
            manifest_fields = fields
        else:
            raise ValueError("unknown sealed recording kind")
        if set(row) != manifest_fields or pcm not in expected:
            raise ValueError("unexpected recording in sealed cohort")
        # JSON comparison preserves the distinction between numbers and booleans.
        if any(json.dumps(row[field]) != json.dumps(expected[pcm].get(field)) for field in fields):
            raise ValueError("recording metadata differs from sealed cohort")
        seen_pcm.add(pcm)
        seen_sources.add(source)
    if seen_pcm != expected.keys():
        raise ValueError("incomplete sealed cohort")
    return speakers


def speaker_interval(hits, trials, groups, confidence):
    """Bound target-weighted recall with speaker-level independent observations."""
    rate = hits / trials
    weight_squares = sum((n / trials) ** 2 for n in groups.values())
    radius = math.sqrt(-math.log1p(-confidence) * weight_squares / 2)
    return [max(0.0, rate - radius), min(1.0, rate + radius)]


def evaluate(receipt, far_budget, recall_floor, *, seal_manifest=None):
    if receipt["schema"] != "pcr02-r1-frozen-point-v1" or receipt["scope"] not in ("development", "sealed"):
        raise ValueError("unknown receipt scope or schema")
    if not math.isfinite(far_budget) or far_budget <= 0 or len(recall_floor) != 2 or any(
            not 0 < floor <= 1 for floor in recall_floor):
        raise ValueError("invalid declared FAR budget or recall floors")
    reference = receipt["points"]["qivw"]
    if reference["library_sha256"] != LIBRARY or reference["resource_sha256"] != RESOURCE:
        raise ValueError("reference does not match locked PCR02 QIVW")
    packets = {}
    for arm in ARMS:
        point = receipt["points"][arm]
        digest(point["point_sha256"], f"{arm} operating point")
        size = point.get("packet_samples", 640)
        allowed = (640,) if arm == "qivw" else (160, 320, 640)
        if type(size) is not int or size not in allowed:
            raise ValueError(f"invalid {arm} packet_samples for operating point")
        wire_bytes = point.get("packet_bytes", size * 2)
        if type(wire_bytes) is not int or wire_bytes != size * 2:
            raise ValueError(f"invalid {arm} packet_bytes for mono PCM16 input")
        packets[arm] = size
    sealed = receipt["scope"] == "sealed"
    if sealed:
        digest(receipt.get("seal_sha256"), "sealed cohort")
    speakers = sealed_speakers(receipt, seal_manifest)

    positives, counts, natural_samples, false, missing = (Counter() for _ in range(5))
    paired = {word: Counter() for word in WORDS}
    speaker_trials = {word: Counter() for word in WORDS}
    extras = {arm: Counter() for arm in ARMS}
    acoustic = {arm: {word: Counter() for word in WORDS} for arm in ARMS}
    assignment = {arm: dict(streams_with_spans=0, movement=Counter(),
                            words={word: Counter() for word in WORDS}) for arm in ARMS}
    disjoint = {arm: [] for arm in ARMS}
    latency = {scope: {word: {label: [] for label in ("qivw_from_label_end", "r1_from_label_end", "r1_minus_qivw")}
                       for word in WORDS} for scope in ("common_correct_single", "both_reported_spans_overlap")}
    delivery_pairs = {word: [] for word in WORDS}
    spans_declared = False
    seen_pcm, seen_natural = set(), set()
    for row in receipt["recordings"]:
        pcm = digest(row["pcm_sha256"], "PCM")
        samples = row["samples"]
        if pcm in seen_pcm or type(samples) is not int or samples <= 0:
            raise ValueError("duplicate PCM or invalid sample count")
        seen_pcm.add(pcm)
        replay = {arm: events(row, arm, samples, packets[arm]) for arm in ARMS}
        spans = {arm: reported_spans(row, arm, replay[arm]) for arm in ARMS}
        if row["kind"] == "positive":
            targets = stream_targets(row["targets"], samples)
            if sealed:
                digest(row.get("labels_sha256"), "positive labels")
            if any(replay[arm] is None for arm in ARMS):
                missing["positive"] += 1
                continue
            delivery, singles, disjoint_slots, spans_by_slot = {}, {}, {}, {}
            for arm in ARMS:
                delivery[arm], errors, _, singles[arm] = _match_stream(targets, [e[0] for e in replay[arm]],
                                                                       [e[1] for e in replay[arm]], samples,
                                                                       packet_samples=packets[arm])
                extras[arm].update(errors)
                spans_declared = spans_declared or spans[arm] is not None
                word_counts, mismatches, spans_by_slot[arm] = scoped_singles(targets, replay[arm], spans[arm], singles[arm])
                for word in WORDS:
                    acoustic[arm][word].update(word_counts[word])
                if spans[arm] is not None:
                    movement, sensitivity = span_assignment_sensitivity(targets, spans[arm], singles[arm])
                    assignment[arm]["streams_with_spans"] += 1
                    assignment[arm]["movement"].update(movement)
                    for word in WORDS:
                        assignment[arm]["words"][word].update(sensitivity[word])
                disjoint[arm].extend(dict(pcm_sha256=pcm, **entry) for entry in mismatches)
                disjoint_slots[arm] = {entry["target"] for entry in mismatches}
            both = singles["qivw"] & singles["r1"]
            overlap = both - disjoint_slots["qivw"] - disjoint_slots["r1"] if all(
                spans[arm] is not None for arm in ARMS) else set()
            for i in sorted(both):
                word, first, end = targets[i]
                q, r = delivery["qivw"][i], delivery["r1"][i]
                ownership = {arm: ("unreported" if spans[arm] is None else
                                   "disjoint" if i in disjoint_slots[arm] else "overlapping") for arm in ARMS}
                delivery_pairs[word].append(dict(pcm_sha256=pcm, target=i, label_span=[first, end],
                                                 delivery_sample=dict(qivw=q, r1=r),
                                                 reported_span={arm: spans_by_slot[arm].get(i) for arm in ARMS},
                                                 r1_minus_qivw_samples=r - q, reported_span_status=ownership))
            for scope, slots in (("common_correct_single", both), ("both_reported_spans_overlap", overlap)):
                for i in slots:
                    word, _, label_end = targets[i]
                    q, r = delivery["qivw"][i], delivery["r1"][i]
                    offsets = latency[scope][word]
                    offsets["qivw_from_label_end"].append(q - label_end)
                    offsets["r1_from_label_end"].append(r - label_end)
                    offsets["r1_minus_qivw"].append(r - q)
            for i, (word, _, _) in enumerate(targets):
                positives[word] += 1
                if speakers is not None:
                    speaker_trials[word][speakers[pcm][i]] += 1
                a, b = (i in singles[arm] for arm in ARMS)
                paired[word][("both" if b else "qivw_only") if a else ("r1_only" if b else "neither")] += 1
                counts["qivw", word] += a
                counts["r1", word] += b
        elif row["kind"] == "natural":
            origin = digest(row["source_sha256"], "natural recording")
            if origin in seen_natural or row["targets"]:
                raise ValueError("duplicate source exposure or positive labels in natural negative")
            seen_natural.add(origin)
            reviewed = row.get("negative_review_sha256")
            if reviewed is not None:
                digest(reviewed, "natural negative review")
            for arm in (*ARMS, "common"):
                arms = ARMS if arm == "common" else (arm,)
                if any(replay[a] is None for a in arms):
                    missing[arm] += 1
                    continue
                natural_samples[arm, "diagnostic"] += samples
                if reviewed:
                    natural_samples[arm, "reviewed"] += samples
                for a in arms:
                    for word, _ in replay[a]:
                        false[arm, a, "diagnostic", word] += 1
                        if reviewed:
                            false[arm, a, "reviewed", word] += 1
        else:
            raise ValueError("unknown recording kind")
    if not seen_pcm:
        raise ValueError("empty cohort")

    # Four marginal bounds (two systems, both sides) at each comparison.
    confidence = 0.9875
    natural = {}
    for subset in ("diagnostic", "reviewed"):
        natural[subset] = {}
        for arm in (*ARMS, "common"):
            hours = natural_samples[arm, subset] / SAMPLES_PER_HOUR
            arms = ARMS if arm == "common" else (arm,)
            entries = {}
            for a in arms:
                entries[a] = {}
                for word in (*WORDS, "all"):
                    count = (sum(false[arm, a, subset, w] for w in WORDS) if word == "all"
                             else false[arm, a, subset, word])
                    entries[a][word] = dict(events=count if hours else None,
                                            interval=rate_interval(count, hours, confidence) if hours else None)
            natural[subset][arm] = dict(hours=hours, arms=entries)

    shared = natural["reviewed"]["common"]
    complete = sealed and not sum(missing.values()) and shared["hours"] > 0
    complete = complete and shared["hours"] == natural["diagnostic"]["common"]["hours"]
    verified = complete and speakers is not None
    total_far = {arm: shared["arms"][arm]["all"]["interval"] for arm in ARMS}
    same_budget = verified and all(bounds[1] <= far_budget for bounds in total_far.values())
    # Forecast exposure under the favorable assumption of no additional false wakes.
    reviewed_hours = shared["hours"]
    additional_hours = {arm: max(0.0, reviewed_hours * (bounds[1] / far_budget - 1)) if bounds else None
                        for arm, bounds in total_far.items()}
    results = {}
    for word, floor in zip(WORDS, recall_floor):
        total = positives[word]
        scores = {}
        for arm in ARMS:
            hit = counts[arm, word]
            scores[arm] = dict(hits=hit, interval=[1 - wilson_upper(total - hit, total, confidence),
                                                  wilson_upper(hit, total, confidence)] if total else None)
            if speakers is not None:
                scores[arm]["speaker_interval"] = (
                    speaker_interval(hit, total, speaker_trials[word], confidence) if total else None)
        q, r = (scores[arm].get("speaker_interval") for arm in ARMS)
        qfar, rfar = (shared["arms"][arm][word]["interval"] for arm in ARMS)
        results[word] = dict(targets=total, arms=scores, pairs=paired[word], recall_floor=floor,
            higher_recall_at_common_far_budget=bool(same_budget and total and r[0] > q[1]),
            lower_far_at_common_recall_floor=bool(verified and total and min(q[0], r[0]) >= floor and rfar[1] < qfar[0]))
        if speakers is not None:
            results[word]["positive_speakers"] = len(speaker_trials[word])
        # An all-hit cohort can only clear the recall floor if its speaker
        # concentration leaves room for the existing confidence radius.
        recall_feasibility = dict(
            minimum_effective_speakers_if_all_hits=(
                math.ceil(-math.log1p(-confidence) / (2 * (1 - floor) ** 2)) if floor < 1 else None),
            effective_speakers=None,
            best_possible_speaker_lower_bound=None,
        )
        if speakers is not None and total:
            trials = speaker_trials[word]
            recall_feasibility["effective_speakers"] = total ** 2 / sum(n ** 2 for n in trials.values())
            recall_feasibility["best_possible_speaker_lower_bound"] = speaker_interval(total, total, trials, confidence)[0]
        results[word]["recall_feasibility"] = recall_feasibility
    result = dict(scope=receipt["scope"], points=receipt["points"], far_budget=far_budget,
                marginal_confidence=confidence, paired_natural_complete=complete,
                sealed_cohort_verified=speakers is not None,
                common_far_budget_demonstrated=bool(same_budget), words=results, natural=natural,
                missing=missing, positive_extras=extras,
                far_feasibility=dict(minimum_reviewed_hours_if_zero_events=poisson_rate_upper(0, 1, confidence) / far_budget,
                                     additional_paired_reviewed_hours_if_no_new_events=additional_hours))
    if spans_declared:
        paired_delivery = {scope: {word: {label: delivery_summary(offsets) for label, offsets in metrics.items()}
                                   for word, metrics in by_word.items()} for scope, by_word in latency.items()}
        paired_tail = {}
        for word, pairs in delivery_pairs.items():
            # Use the same order statistic as delivery_summary and keep ties at its boundary.
            ordered = sorted(pairs, key=lambda row: (-row["r1_minus_qivw_samples"], row["pcm_sha256"], row["target"]))
            cutoff_index = len(ordered) - (len(ordered) * 95 + 99) // 100
            cutoff = ordered[cutoff_index]["r1_minus_qivw_samples"] if ordered else None
            paired_tail[word] = dict(p95_samples=cutoff, pairs=[row for row in ordered
                                                               if row["r1_minus_qivw_samples"] >= cutoff])
        result["reported_span_audit"] = dict(singles=acoustic, disjoint_events=disjoint,
                                              paired_delivery_ms=paired_delivery, paired_delivery_tail=paired_tail,
                                              assignment_sensitivity=assignment)
    return result


def evaluate_comparisons(budget_receipt, recall_receipt, far_budget, recall_floor, *, seal_manifest=None):
    budget = evaluate(budget_receipt, far_budget, recall_floor, seal_manifest=seal_manifest)
    recall = evaluate(recall_receipt, far_budget, recall_floor, seal_manifest=seal_manifest)
    if (budget_receipt["scope"], budget_receipt.get("seal_sha256")) != (
            recall_receipt["scope"], recall_receipt.get("seal_sha256")):
        raise ValueError("different cohort scope or seal across comparisons")
    if budget_receipt["points"]["r1"] != recall_receipt["points"]["r1"]:
        raise ValueError("different frozen R1 operating point across comparisons")

    fields = ("kind", "samples", "targets", "labels_sha256", "source_sha256",
              "negative_review_sha256", "r1", "r1_spans")
    budget_rows = {row["pcm_sha256"]: row for row in budget_receipt["recordings"]}
    recall_rows = {row["pcm_sha256"]: row for row in recall_receipt["recordings"]}
    if budget_rows.keys() != recall_rows.keys():
        raise ValueError("different PCM cohorts across comparisons")
    for pcm, row in budget_rows.items():
        for field in fields:
            if row.get(field) != recall_rows[pcm].get(field):
                raise ValueError(f"different {field} for PCM {pcm} across comparisons")

    words = {word: dict(
        higher_recall_at_common_far_budget=budget["words"][word]["higher_recall_at_common_far_budget"],
        lower_far_at_common_recall_floor=recall["words"][word]["lower_far_at_common_recall_floor"])
        for word in WORDS}
    return dict(scope=budget["scope"], seal_sha256=budget_receipt.get("seal_sha256"),
                words=words, common_far_budget=budget, common_recall_floor=recall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--recall-receipt", type=Path,
                        help="compare FAR with a separately frozen QIVW point on the identical cohort")
    parser.add_argument("--seal-manifest", type=Path, help="frozen cohort manifest for a sealed comparison")
    parser.add_argument("--far-budget", required=True, type=float)
    parser.add_argument("--recall-floor", required=True, type=float, nargs=2, metavar=("K1", "K2"))
    args = parser.parse_args()
    try:
        raw = args.receipt.read_bytes()
        receipt = json.loads(raw, object_pairs_hook=unique_keys)
        manifest = args.seal_manifest.read_bytes() if args.seal_manifest else None
        identities = dict(receipt_sha256=hashlib.sha256(raw).hexdigest())
        if args.recall_receipt is None:
            result = evaluate(receipt, args.far_budget, args.recall_floor, seal_manifest=manifest)
        else:
            recall_raw = args.recall_receipt.read_bytes()
            recall_receipt = json.loads(recall_raw, object_pairs_hook=unique_keys)
            result = evaluate_comparisons(receipt, recall_receipt, args.far_budget, args.recall_floor,
                                          seal_manifest=manifest)
            identities["recall_receipt_sha256"] = hashlib.sha256(recall_raw).hexdigest()
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(dict(**identities, **result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
