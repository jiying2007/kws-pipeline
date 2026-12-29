import copy
from hashlib import sha256
import json
import unittest

from tools.codex_assets.pcr02_operating_point import evaluate, evaluate_comparisons
from tools.codex_assets.pcr02_qivw_pair import LIBRARY, RESOURCE


def receipt():
    return dict(schema="pcr02-r1-frozen-point-v1", scope="sealed", seal_sha256="a" * 64,
                points=dict(qivw=dict(library_sha256=LIBRARY, resource_sha256=RESOURCE,
                                      point_sha256="b" * 64), r1=dict(point_sha256="c" * 64)),
                recordings=[dict(kind="positive", pcm_sha256="d" * 64, labels_sha256="e" * 64,
                                 samples=16000, targets=[[1, 0, 3200], [2, 8000, 11200]],
                                 qivw=[[1, 3200], [1, 3840], [2, 11520]],
                                 r1=[[1, 3200], [2, 11520]]),
                            dict(kind="natural", pcm_sha256="f" * 64, source_sha256="0" * 64,
                                 negative_review_sha256="1" * 64, samples=57600000, targets=[],
                                 qivw=[], r1=[])])


def bind_seal(data, *, one_speaker=False):
    records = []
    for row in data["recordings"]:
        if row["kind"] == "positive":
            row.setdefault("source_sha256", sha256(f'{row["pcm_sha256"]}/source'.encode()).hexdigest())
        sealed = {k: v for k, v in row.items() if k not in ("qivw", "r1", "qivw_spans", "r1_spans")}
        if row["kind"] == "positive":
            sealed["speaker_sha256"] = [
                sha256(f'{row["pcm_sha256"]}/{0 if one_speaker else i}'.encode()).hexdigest()
                for i, _ in enumerate(row["targets"])]
        records.append(sealed)
    manifest = json.dumps(dict(schema="pcr02-r1-sealed-cohort-v1", recordings=records)).encode()
    data["seal_sha256"] = sha256(manifest).hexdigest()
    return manifest


class OperatingPointTest(unittest.TestCase):
    def test_no_event_is_not_zero_population_rate(self):
        result = evaluate(receipt(), 1.0, [0.5, 0.5])
        self.assertTrue(result["paired_natural_complete"])
        self.assertFalse(result["common_far_budget_demonstrated"])
        self.assertGreater(result["natural"]["reviewed"]["common"]["arms"]["r1"]["all"]["interval"][1], 4)
        self.assertEqual(result["words"][1]["pairs"], {"r1_only": 1})
        self.assertEqual(result["positive_extras"]["qivw"]["duplicate"], 1)

    def test_missing_natural_run_preserves_arm_exposure_only(self):
        row = receipt()
        row["recordings"][1]["r1"] = None
        result = evaluate(row, 10.0, [0.5, 0.5])
        reviewed = result["natural"]["reviewed"]
        self.assertEqual(reviewed["qivw"]["hours"], 1)
        self.assertEqual(reviewed["common"]["hours"], 0)
        self.assertIsNone(reviewed["r1"]["arms"]["r1"][1]["events"])
        self.assertIsNone(reviewed["r1"]["arms"]["r1"][1]["interval"])
        self.assertFalse(result["common_far_budget_demonstrated"])

    def test_qualification_coverage_forecast_uses_reviewed_exposure_and_speaker_weights(self):
        row = receipt()
        row["recordings"][1]["qivw"] = [[2, 640]]
        result = evaluate(row, 0.10, [0.95, 0.95], seal_manifest=bind_seal(row))
        far = result["far_feasibility"]
        self.assertAlmostEqual(far["minimum_reviewed_hours_if_zero_events"], 43.820266, places=5)
        additional = far["additional_paired_reviewed_hours_if_no_new_events"]
        self.assertAlmostEqual(additional["r1"], far["minimum_reviewed_hours_if_zero_events"] - 1)
        self.assertGreater(additional["qivw"], additional["r1"])
        for word in (1, 2):
            recall = result["words"][word]["recall_feasibility"]
            self.assertEqual(recall["minimum_effective_speakers_if_all_hits"], 877)
            self.assertEqual(recall["effective_speakers"], 1)
            self.assertEqual(recall["best_possible_speaker_lower_bound"], 0)

        del row["recordings"][1]["negative_review_sha256"]
        result = evaluate(row, 0.10, [0.95, 1.0])
        self.assertEqual(result["far_feasibility"]["additional_paired_reviewed_hours_if_no_new_events"],
                         {"qivw": None, "r1": None})
        self.assertIsNone(result["words"][1]["recall_feasibility"]["effective_speakers"])
        self.assertIsNone(result["words"][2]["recall_feasibility"]["minimum_effective_speakers_if_all_hits"])

    def test_transcript_only_and_duplicate_sources(self):
        row = receipt()
        del row["recordings"][1]["negative_review_sha256"]
        result = evaluate(row, 10, [0.5, 0.5])
        self.assertEqual(result["natural"]["diagnostic"]["common"]["hours"], 1)
        self.assertFalse(result["paired_natural_complete"])
        copied = copy.deepcopy(row["recordings"][1])
        copied["pcm_sha256"] = "2" * 64
        row["recordings"].append(copied)
        with self.assertRaisesRegex(ValueError, "duplicate source"):
            evaluate(row, 10, [0.5, 0.5])

    def test_rejects_wrong_locked_library_and_noncausal_events(self):
        row = receipt()
        row["points"]["qivw"]["library_sha256"] = "3" * 64
        with self.assertRaisesRegex(ValueError, "locked PCR02"):
            evaluate(row, 10, [0.5, 0.5])
        row = receipt()
        row["recordings"][0]["r1"].reverse()
        with self.assertRaisesRegex(ValueError, "noncausal"):
            evaluate(row, 10, [0.5, 0.5])

    def test_operating_points_retain_their_declared_packet_clocks(self):
        row = receipt()
        positive, natural = row["recordings"]
        positive["r1"][0][1] = 3520
        natural["r1"] = [[2, 320]]
        with self.assertRaisesRegex(ValueError, "callback input block ends"):
            evaluate(row, 10.0, [0.5, 0.5])

        row["points"]["r1"]["packet_samples"] = 320
        result = evaluate(row, 10.0, [0.5, 0.5])
        self.assertEqual(result["words"][1]["arms"]["r1"]["hits"], 1)
        self.assertEqual(result["natural"]["diagnostic"]["common"]["arms"]["r1"][2]["events"], 1)
        self.assertFalse(result["common_far_budget_demonstrated"])

        positive["qivw"][0][1] = 3520
        with self.assertRaisesRegex(ValueError, "callback input block ends"):
            evaluate(row, 10.0, [0.5, 0.5])
        row["points"]["qivw"]["packet_samples"] = 320
        with self.assertRaisesRegex(ValueError, "invalid qivw packet_samples"):
            evaluate(row, 10.0, [0.5, 0.5])

    def test_rejects_packet_bytes_confused_with_sample_count(self):
        row = receipt()
        row["points"]["qivw"].update(packet_samples=640, packet_bytes=640)
        with self.assertRaisesRegex(ValueError, "invalid qivw packet_bytes"):
            evaluate(row, 10.0, [0.5, 0.5])
        row["points"]["qivw"]["packet_bytes"] = 1280
        self.assertEqual(evaluate(row, 10.0, [0.5, 0.5])["words"][2]["arms"]["qivw"]["hits"], 1)

    def test_comparisons_can_pass_on_reviewed_paired_exposure(self):
        row = receipt()
        positive, natural = row["recordings"]
        positive["samples"] = 256 * 12800
        positive["targets"] = [[i % 2 + 1, i * 12800, i * 12800 + 640] for i in range(256)]
        positive["r1"] = [[word, end] for word, _, end in positive["targets"]]
        positive["qivw"] = positive["r1"][:128]
        natural["samples"] *= 100
        natural["qivw"] = [[i % 2 + 1, (i + 1) * 640] for i in range(40)]
        seal = bind_seal(row)
        result = evaluate(row, 1.0, [0.3, 0.3], seal_manifest=seal)
        self.assertTrue(result["sealed_cohort_verified"])
        self.assertTrue(result["common_far_budget_demonstrated"])
        for word in (1, 2):
            self.assertTrue(result["words"][word]["higher_recall_at_common_far_budget"])
            self.assertTrue(result["words"][word]["lower_far_at_common_recall_floor"])

        reported = evaluate(row, 1.0, [0.3, 0.3])
        self.assertFalse(reported["sealed_cohort_verified"])
        self.assertFalse(reported["common_far_budget_demonstrated"])
        for word in (1, 2):
            self.assertFalse(reported["words"][word]["higher_recall_at_common_far_budget"])
            self.assertFalse(reported["words"][word]["lower_far_at_common_recall_floor"])

        clustered = evaluate(row, 1.0, [0.3, 0.3], seal_manifest=bind_seal(row, one_speaker=True))
        for word in (1, 2):
            self.assertEqual(clustered["words"][word]["positive_speakers"], 1)
            self.assertEqual(clustered["words"][word]["arms"]["r1"]["speaker_interval"], [0, 1])
            self.assertFalse(clustered["words"][word]["higher_recall_at_common_far_budget"])
            self.assertFalse(clustered["words"][word]["lower_far_at_common_recall_floor"])

    def test_seal_rejects_changed_bytes_metadata_and_reused_original(self):
        row = receipt()
        seal = bind_seal(row)
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate(row, 1.0, [0.5, 0.5], seal_manifest=seal + b"\n")
        changed = copy.deepcopy(row)
        changed["recordings"][0]["targets"][0][2] -= 1
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            evaluate(changed, 1.0, [0.5, 0.5], seal_manifest=seal)
        duplicate = copy.deepcopy(row["recordings"][0])
        duplicate["pcm_sha256"] = "2" * 64
        row["recordings"].append(duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate sealed PCM or original"):
            evaluate(row, 1.0, [0.5, 0.5], seal_manifest=bind_seal(row))

    def test_two_comparisons_use_their_own_qivw_point_with_a_shared_r1_run(self):
        budget = receipt()
        positive, natural = budget["recordings"]
        positive["samples"] = 1024 * 12800
        positive["targets"] = [[i % 2 + 1, i * 12800, i * 12800 + 640] for i in range(1024)]
        positive["r1"] = [[word, end] for word, _, end in positive["targets"]]
        positive["qivw"] = positive["r1"][:512]
        natural["samples"] *= 100

        seal = bind_seal(budget)
        recall = copy.deepcopy(budget)
        recall["points"]["qivw"]["point_sha256"] = "2" * 64
        recall["recordings"][0]["qivw"] = positive["r1"]
        recall["recordings"][1]["qivw"] = [[i % 2 + 1, (i + 1) * 640] for i in range(200)]
        recall["recordings"].reverse()

        report = evaluate_comparisons(budget, recall, 1.0, [0.9, 0.9], seal_manifest=seal)
        for word in (1, 2):
            with self.subTest(word=word):
                self.assertTrue(report["words"][word]["higher_recall_at_common_far_budget"])
                self.assertTrue(report["words"][word]["lower_far_at_common_recall_floor"])
                self.assertFalse(report["common_far_budget"]["words"][word]["lower_far_at_common_recall_floor"])
                self.assertFalse(report["common_recall_floor"]["words"][word]["higher_recall_at_common_far_budget"])

    def test_rejects_a_different_run_or_provenance_between_points(self):
        for location, field, changed, message in (
                ("header", "seal_sha256", "2" * 64, "cohort scope or seal"),
                ("r1", "point_sha256", "2" * 64, "R1 operating point"),
                (0, "pcm_sha256", "2" * 64, "PCM cohorts"),
                (0, "targets", [[1, 0, 3100], [2, 8000, 11200]], "different targets"),
                (0, "labels_sha256", "2" * 64, "different labels_sha256"),
                (0, "r1", [[1, 3200]], "different r1"),
                (0, "r1_spans", [[1, 3200, 0, 3000], [2, 11520, 8100, 11200]], "different r1_spans"),
                (1, "source_sha256", "2" * 64, "different source_sha256"),
                (1, "samples", 57600001, "different samples"),
                (1, "negative_review_sha256", "2" * 64, "different negative_review_sha256")):
            with self.subTest(field=field):
                budget, recall = receipt(), receipt()
                if location == "header":
                    row = recall
                elif location == "r1":
                    row = recall["points"]["r1"]
                else:
                    row = recall["recordings"][location]
                row[field] = changed
                with self.assertRaisesRegex(ValueError, message):
                    evaluate_comparisons(budget, recall, 1.0, [0.5, 0.5])

    def test_span_audit_detects_pre_onset_callback_without_rescoring_it(self):
        row = receipt()
        result = evaluate(row, 1.0, [0.5, 0.5])
        row["recordings"][0]["r1_spans"] = [[1, 3200, 0, 3100], [2, 11520, 4600, 8000]]
        audited = evaluate(row, 1.0, [0.5, 0.5])
        spans = audited.pop("reported_span_audit")
        self.assertEqual(result, audited)
        self.assertEqual(spans["singles"]["r1"][1], {"overlapping": 1})
        self.assertEqual(spans["singles"]["r1"][2], {"disjoint": 1})
        self.assertEqual(spans["singles"]["qivw"][2], {"unreported": 1})
        self.assertEqual(spans["disjoint_events"]["r1"], [dict(pcm_sha256="d" * 64, target=1, word=2,
            label_span=[8000, 11200], reported_span=[4600, 8000], delivery_sample=11520)])

    def test_span_audit_validates_event_identity_and_clock(self):
        for spans in ([], [[1, 3200, 0, 3100], [1, 11520, 4600, 8000]],
                      [[1, 3200, 0, 3201], [2, 11520, 4600, 8000]]):
            with self.subTest(spans=spans):
                row = receipt()
                row["recordings"][0]["r1_spans"] = spans
                with self.assertRaisesRegex(ValueError, "r1 reported span"):
                    evaluate(row, 1.0, [0.5, 0.5])

    def test_span_sensitivity_reassigns_previous_target_and_excludes_ties(self):
        row = receipt()
        positive = row["recordings"][0]
        positive.update(targets=[[1, 0, 4000], [2, 4000, 8000], [2, 8000, 11200]],
                        r1=[[1, 4480], [2, 8320], [2, 11520]],
                        r1_spans=[[1, 4480, 1600, 4160], [2, 8320, 6000, 8000],
                                  [2, 11520, 7000, 9000]])
        audited = evaluate(row, 1.0, [0.5, 0.5])
        sensitivity = audited.pop("reported_span_audit")["assignment_sensitivity"]["r1"]
        self.assertEqual(sensitivity["streams_with_spans"], 1)
        self.assertEqual(sensitivity["movement"], {"to_earlier_target": 2, "tied_overlap": 1})
        self.assertEqual(sensitivity["words"], {
            1: {"max_overlap_correct_single": 1, "targets_with_spans": 1},
            2: {"max_overlap_correct_single": 1, "targets_with_spans": 2}})
        del positive["r1_spans"]
        self.assertEqual(audited, evaluate(row, 1.0, [0.5, 0.5]))

    def test_delivery_tail_uses_only_common_single_and_explicitly_overlapping_spans(self):
        row = receipt()
        positive = row["recordings"][0]
        positive.update(samples=32000, targets=[[1, 0, 3200], [2, 8000, 11200], [2, 18000, 21000]],
                        qivw=[[1, 3200], [1, 3840], [2, 10240], [2, 20480]],
                        r1=[[1, 3200], [2, 11520], [2, 22400]],
                        qivw_spans=[[1, 3200, 0, 3000], [1, 3840, 0, 3200],
                                    [2, 10240, 4500, 8000], [2, 20480, 18200, 20200]],
                        r1_spans=[[1, 3200, 0, 3100], [2, 11520, 8600, 11000], [2, 22400, 18100, 21000]])
        audit = evaluate(row, 1, [0.5, 0.5])["reported_span_audit"]
        paired = audit["paired_delivery_ms"]
        common, overlap = paired["common_correct_single"], paired["both_reported_spans_overlap"]
        self.assertEqual(common[1]["r1_minus_qivw"]["count"], 0)
        self.assertEqual(common[2]["r1_minus_qivw"], dict(count=2, p50=80, p95=120))
        self.assertEqual(overlap[2]["qivw_from_label_end"], dict(count=1, p50=-32.5, p95=-32.5))
        self.assertEqual(overlap[2]["r1_from_label_end"], dict(count=1, p50=87.5, p95=87.5))
        self.assertEqual(audit["paired_delivery_tail"][1], dict(p95_samples=None, pairs=[]))
        self.assertEqual(audit["paired_delivery_tail"][2], dict(p95_samples=1920, pairs=[dict(
            pcm_sha256="d" * 64, target=2, label_span=[18000, 21000],
            delivery_sample=dict(qivw=20480, r1=22400), r1_minus_qivw_samples=1920,
            reported_span=dict(qivw=[18200, 20200], r1=[18100, 21000]),
            reported_span_status=dict(qivw="overlapping", r1="overlapping"))]))
        del positive["qivw_spans"]
        audit = evaluate(row, 1, [0.5, 0.5])["reported_span_audit"]
        paired = audit["paired_delivery_ms"]
        self.assertEqual(paired["both_reported_spans_overlap"][2]["r1_minus_qivw"],
                         dict(count=0, p50=None, p95=None))
        self.assertEqual(audit["paired_delivery_tail"][2]["pairs"][0]["reported_span_status"]["qivw"],
                         "unreported")
