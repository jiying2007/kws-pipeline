#!/usr/bin/env python3
"""Invented opened-calibration packets only; no original study, scorer or model."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_calibration_feasibility as audit


def saved(truth="A", engine="engine-a", winner="A", eligible=True, margin=1,
          outcomes=("UNKNOWN", "A"), expected="A", open_id=None):
    return dict(truth=truth, engine=engine, winner=winner, eligible=eligible,
                margin=margin, outcomes=list(outcomes), expected=expected, open_id=open_id)


def write(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class Fixture:
    def __init__(self, root, rows, cuts=None, own="1", engine="1", passed=True):
        self.root = root
        (root / "evidence").mkdir()
        (root / "requests").mkdir()
        self.paths = {key: root / "evidence" / (key + ".json") for key in audit.INPUTS}
        self.path = root / "requests" / "audit.json"
        cuts = {"A": 0} if cuts is None else cuts
        labels, measures, support = [], [], {}
        for i, row in enumerate(rows):
            ident = "invented-" + str(i)
            labels.append(dict(id=ident, condition_id=row["truth"], engine=row["engine"]))
            measures.append(dict(id=ident, winner=row["winner"], open_id=row["open_id"],
                eligible=row["eligible"], margin=row["margin"], cut_outcomes=row["outcomes"],
                decision="DO_NOT_USE_SAVED_R3_DECISION", research_decision="DO_NOT_USE_SAVED_R3_DECISION"))
            # Expected locked outcomes are supplied by each counterexample, not computed by the implementation.
            support.setdefault(row["engine"], 0)
            support[row["engine"]] += row["expected"] == row["truth"] and row["truth"] in cuts
        common = dict(role="scorer_calibration", batch_id="invented-opened-calibration",
            protocol_sha256="1" * 64, scorer_sha256="2" * 64, worker_sha256="3" * 64,
            source_registration_sha256="4" * 64, source_manifest_sha256="5" * 64,
            upstream_anonymous_sha256="6" * 64, planned_rows=len(rows), receipt_count=4 * len(rows),
            counts=dict(engine_support=support, worst_engine_support=min(support.values()),
                        zero_false_combinations=1 if passed else 0))
        self.docs = {
            "design": dict(schema="kws-final-ipa-design-v1", role=common["role"], batch_id=common["batch_id"],
                protocol_sha256=common["protocol_sha256"], scorer_sha256=common["scorer_sha256"],
                worker_sha256=common["worker_sha256"], historical_pcm_sha256="7" * 64,
                training_authority=False, rows=labels),
            "scores": dict(schema="kws-contrast-pronunciation-r17-anonymous-v1", n=len(rows), rows=measures,
                model_manifest_sha256=common["scorer_sha256"], manifest_sha256=common["source_manifest_sha256"],
                upstream_scores_sha256=common["upstream_anonymous_sha256"],
                formal_gate_authority=False, training_authority=False),
            "calibration": dict(copy.deepcopy(common), passed=passed),
            "thresholds": dict(copy.deepcopy(common), schema="kws-contrast-pronunciation-r17-calibration-v1",
                scorer=common["scorer_sha256"], thresholds=cuts, historical_pcm_sha256="7" * 64),
        }
        self.request = dict(schema=audit.REQUEST_SCHEMA, scope="calibration", opened=True,
            context="prospective-development", inputs={}, requirements=dict(min_own_rate=own,
                min_engine_rate=engine, min_samples_per_name_engine=1))
        self.seal()

    def seal(self):
        design_sha = write(self.paths["design"], self.docs["design"])
        scores_sha = write(self.paths["scores"], self.docs["scores"])
        for key in ("calibration", "thresholds"):
            self.docs[key].update(design_sha256=design_sha, anonymous_sha256=scores_sha)
        self.docs["thresholds"]["calibration_design_sha256"] = design_sha
        for key, path in self.paths.items():
            digest = write(path, self.docs[key])
            self.request["inputs"][key] = dict(path=str(path), sha256=digest)
        write(self.path, self.request)

    def report(self):
        return audit.audit(self.path)

    def snapshot(self):
        return {path: path.read_bytes() for path in (*self.paths.values(), self.path)}


class FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def fixture(self, rows, **kwargs):
        return Fixture(self.root, rows, **kwargs)

    def test_aggregate_pass_cannot_hide_a_name_with_no_reachable_support(self):
        rows = [saved(engine=e) for e in ("engine-a", "engine-b") for _ in range(2)]
        rows += [saved(truth="B", engine=e, winner="B", eligible=False,
                       outcomes=("UNKNOWN", "UNKNOWN"), expected="UNKNOWN")
                 for e in ("engine-a", "engine-b") for _ in range(2)]
        fixture = self.fixture(rows, cuts={"A": 0, "B": 0}, own="5/6", engine="2/3")
        before = fixture.snapshot()
        result = fixture.report()
        self.assertTrue(result["reported_aggregate_calibration_passed"])
        self.assertTrue(result["aggregate_pass_masks_support_gap"])
        self.assertEqual(result["individual_ceiling_assessment"], "necessary_condition_failed")
        b = result["per_name"]["B"]
        self.assertEqual(b["overall"], dict(denominator=4, required=4, selected_support=0,
            all_real_cuts_upper_bound=0, zero_wrong_named_upper_bound=0))
        self.assertEqual(b["by_engine"]["engine-a"]["required"], 2)
        self.assertFalse(result["saved_decision_fields_used"])
        self.assertEqual(before, fixture.snapshot())

    def test_ineligible_wrong_winner_can_still_support_the_saved_branch_name(self):
        fixture = self.fixture([
            saved(winner="B", eligible=False, outcomes=("A", "UNKNOWN")),
            saved(truth="B", winner="B", eligible=False, outcomes=("B", "B"), expected="B"),
        ], cuts={"A": 0, "B": 0})
        result = fixture.report()
        self.assertEqual(result["per_name"]["A"]["overall"]["all_real_cuts_upper_bound"], 1)
        self.assertEqual(result["per_name"]["A"]["overall"]["selected_support"], 1)
        self.assertTrue(result["zero_wrong_named_table_exists"])
        self.assertFalse(result["has_diagnostic_findings"])

    def test_shared_cut_conflict_and_tied_margins_are_not_per_row_maxima(self):
        for second_margin in (1, 2):
            with self.subTest(second_margin=second_margin), tempfile.TemporaryDirectory() as directory:
                fixture = Fixture(Path(directory), [saved(margin=1),
                    saved(margin=second_margin, outcomes=("A", "UNKNOWN"), expected="UNKNOWN")])
                result = fixture.report()
                self.assertEqual(result["per_name"]["A"]["overall"]["all_real_cuts_upper_bound"], 1)
                self.assertEqual(result["per_name"]["A"]["overall"]["zero_wrong_named_upper_bound"], 1)
                self.assertEqual(result["individual_ceiling_assessment"], "necessary_condition_failed")

    def test_constant_wrong_name_has_no_zero_error_cut_even_with_eligibility(self):
        fixture = self.fixture([saved(truth="B", winner="B", outcomes=("A", "A"))],
                               cuts={"A": 0, "B": 0}, passed=False)
        result = fixture.report()
        self.assertFalse(result["zero_wrong_named_table_exists"])
        self.assertEqual(result["winner_groups_without_zero_error_choice"], ["B"])
        self.assertIsNone(result["per_name"]["A"]["overall"]["zero_wrong_named_upper_bound"])
        self.assertEqual(result["individual_ceiling_assessment"], "necessary_condition_failed")

    def test_engine_marginals_do_not_claim_joint_feasibility_and_overall_is_not_reserved(self):
        fixture = self.fixture([saved(engine="overall", margin=1),
            saved(engine="other-engine", margin=2, outcomes=("A", "UNKNOWN"), expected="UNKNOWN")],
            own="1/2", engine="1", passed=False)
        result = fixture.report()
        counts = result["per_name"]["A"]
        self.assertEqual(counts["overall"]["denominator"], 2)
        self.assertEqual(set(counts["by_engine"]), {"overall", "other-engine"})
        self.assertTrue(all(row["all_real_cuts_upper_bound"] == 1 for row in counts["by_engine"].values()))
        self.assertEqual(result["individual_ceiling_assessment"], "not_ruled_out_by_individual_ceilings")
        self.assertIn("not established", result["joint_feasibility"])
        self.assertTrue(result["has_diagnostic_findings"])

    def test_resealed_conflicting_provenance_and_bad_row_contracts_are_rejected(self):
        changes = [
            lambda f: f.docs["design"].update(worker_sha256="8" * 64),
            lambda f: f.docs["design"].update(scorer_sha256="8" * 64),
            lambda f: f.docs["design"].update(historical_pcm_sha256="8" * 64),
            lambda f: f.docs["design"].update(training_authority=True),
            lambda f: f.docs["thresholds"].update(batch_id="other-batch"),
            lambda f: (f.docs["design"].pop("batch_id"),
                       f.docs["calibration"].update(batch_id=None),
                       f.docs["thresholds"].update(batch_id=None)),
            lambda f: f.docs["calibration"].update(thresholds={"A": 99}),
            lambda f: f.docs["calibration"].update(threshold_lock_file_sha256="8" * 64),
            lambda f: f.docs["scores"]["rows"].append(copy.deepcopy(f.docs["scores"]["rows"][0])),
            lambda f: f.docs["scores"]["rows"][0].update(id="unmatched"),
            lambda f: f.docs["scores"]["rows"][0].update(margin=True),
            lambda f: f.docs["scores"]["rows"][0].update(margin=float("nan")),
            lambda f: f.docs["scores"]["rows"][0].update(winner=None),
            lambda f: (f.docs["calibration"].update(receipt_count=True),
                       f.docs["thresholds"].update(receipt_count=True)),
        ]
        for index, change in enumerate(changes):
            with self.subTest(counterexample=index), tempfile.TemporaryDirectory() as directory:
                fixture = Fixture(Path(directory), [saved()])
                change(fixture)
                fixture.seal()  # Re-pinning bytes must not bypass internal contradictions.
                with self.assertRaises(ValueError):
                    fixture.report()

    def test_opened_declaration_and_blind_role_stop_before_scores_are_opened(self):
        fixture = self.fixture([saved()])
        original = audit.document
        for change, expected_labels in ((lambda: fixture.request.update(opened=False), ["request"]),
            (lambda: (fixture.request.update(opened=True), fixture.docs["design"].update(role="scorer_blind")),
             ["request", "design"])):
            change()
            fixture.seal()
            with patch.object(audit, "document", wraps=original) as reads:
                with self.assertRaises(ValueError):
                    fixture.report()
                self.assertEqual([call.args[1] for call in reads.call_args_list], expected_labels)

    def test_sha_mismatch_and_duplicate_json_keys_are_not_accepted(self):
        fixture = self.fixture([saved()])
        fixture.request["inputs"]["scores"]["sha256"] = "0" * 64
        write(fixture.path, fixture.request)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            fixture.report()
        fixture.seal()
        fixture.path.write_text(fixture.path.read_text().replace('{', '{"opened":true,', 1))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            fixture.report()
        fixture.seal()
        fixture.paths["scores"].write_text(fixture.paths["scores"].read_text().replace(
            '{', '{"unused_metadata":{"bad":1e999},', 1))
        fixture.request["inputs"]["scores"]["sha256"] = hashlib.sha256(
            fixture.paths["scores"].read_bytes()).hexdigest()
        write(fixture.path, fixture.request)
        with self.assertRaisesRegex(ValueError, "non-finite JSON number"):
            fixture.report()

    def test_report_output_cannot_touch_input_directories_or_overwrite_even_through_alias(self):
        fixture = self.fixture([saved()])
        alias = self.root / "evidence-alias"
        alias.symlink_to(self.root / "evidence", target_is_directory=True)
        before = fixture.snapshot()
        for target in (fixture.paths["design"], self.root / "evidence" / "new.json",
                       self.root / "requests" / "new.json", alias / "new.json"):
            with self.subTest(target=target.name), self.assertRaisesRegex(ValueError, "outside every input directory"):
                audit.audit(fixture.path, target)
        existing = self.root / "report.json"
        existing.write_text("keep existing report")
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            audit.audit(fixture.path, existing)
        self.assertEqual(before, fixture.snapshot())
        self.assertEqual(existing.read_text(), "keep existing report")

    def test_cli_exit_codes_and_report_are_diagnostic_without_authority_or_new_cuts(self):
        fixture = self.fixture([saved(eligible=False, expected="UNKNOWN")], passed=False)
        fixture.request["context"] = "post-terminal-development"
        fixture.seal()
        before = fixture.snapshot()
        command = [sys.executable, "-I", "-S", "-B", str(ROOT / "tools/audit_calibration_feasibility.py"),
                   "--request", str(fixture.path)]
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["evidence_class"], "post-terminal-development-diagnostic")
        self.assertEqual(result["context"], "post-terminal-development")
        for field in ("formal_gate_authority", "intake_authority", "training_authority", "threshold_selection_performed"):
            self.assertIs(result[field], False)
        self.assertNotIn("thresholds", result)
        self.assertEqual(result["new_model_calls"], 0)
        self.assertEqual(result["new_scorer_calls"], 0)
        output = self.root / "new-report.json"
        completed = subprocess.run(command + ["--fail-on-findings", "--output", str(output)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 1, completed.stderr)
        self.assertEqual(json.loads(output.read_text()), result)
        completed = subprocess.run(command + ["--output", str(output)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 2)
        self.assertEqual(completed.stdout, "")
        loop_a, loop_b = self.root / "loop-a", self.root / "loop-b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        invalid = subprocess.run(command[:-1] + [str(loop_a)], capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertNotIn("Traceback", invalid.stderr)
        self.assertEqual(before, fixture.snapshot())


if __name__ == "__main__":
    unittest.main()
