"""Independent temporary-ledger tests. Never use a production ledger or NN.

By default the adjacent budget.py is tested; --module can select an exact source
snapshot. All writes are under TemporaryDirectory fixtures. No actual project
ledger or private dataset is opened. Run this file as a standalone CI script.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def pin(path):
    raw = path.read_bytes()
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


class Fixture:
    def __init__(self, root, old_fits=0, old_updates=0):
        self.root = root
        self.ledger = root / "ledger"
        self.ledger.mkdir()
        self.priors = []
        self.holdouts = []
        for candidate, seed in [("MERO", 75001), ("VOSEN", 75002)]:
            # Legacy names intentionally do not obey the new arm's hash rule.
            prior = self.ledger / ("fit-legacy-" + candidate + ".json")
            prior.write_bytes(encode({"arm": "W1R-short-input-native-pcm-v2", "candidate": candidate,
                                      "seed": seed, "updates_reserved": 2048}))
            self.priors.append(prior)
            holdout = self.ledger / ("holdout-" + candidate + ".json")
            holdout.write_bytes(encode({"schema": "kws-weak-holdout-once-v2", "candidate": candidate,
                                        "arm": "W1R-short-input-native-pcm-v2", "retry_allowed": False}))
            self.holdouts.append(holdout)
        self.original_bytes = {p: p.read_bytes() for p in self.priors + self.holdouts}
        self.audit_path = root / "audit.json"
        self.audit = {"schema": "kws-dualwakeword-global-budget-audit-v1",
                      "ledger_absolute_path": str(self.ledger), "global_max_fits": 16,
                      "global_max_updates": 32768, "historical_target_fits": old_fits,
                      "historical_target_updates": old_updates}
        self.audit_path.write_bytes(encode(self.audit))
        self.baseline_path = root / "baseline.json"
        self.baseline = {"schema": "kws-weak-phone-existing-budget-baseline-v1",
                         "global_ledger": str(self.ledger), "global_budget_audit": pin(self.audit_path),
                         "prior_fit_records": [pin(p) for p in self.priors],
                         "preserved_non_fit_records": [pin(p) for p in self.holdouts],
                         "prior_fits": 2, "prior_reserved_updates": 4096}
        self.baseline_path.write_bytes(encode(self.baseline))
        self.protocol = {"arm": MODULE.ARM, "global_ledger": str(self.ledger),
                         "global_budget_audit": pin(self.audit_path), "budget_baseline": pin(self.baseline_path),
                         "train_dataset": {"sha256": "b" * 64},
                         "training": {"seeds": {"MERO": 76001, "VOSEN": 76002},
                                      "updates_per_fit": 2048, "max_fits": 2},
                         "output_directories": {c: str(root / c) for c in ("MERO", "VOSEN")}}

    def repin_baseline(self):
        self.baseline_path.write_bytes(encode(self.baseline))
        self.protocol["budget_baseline"] = pin(self.baseline_path)

    def reserve(self, candidate="MERO", protocol_sha="a" * 64):
        return MODULE.reserve_fit(self.protocol, protocol_sha, "b" * 64, candidate,
                                  self.protocol["output_directories"][candidate])

    def new_records(self):
        return [p for p in self.ledger.glob("fit-*.json") if p not in self.priors]


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="weak-phone-budget-no-nn-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fx = Fixture(self.root)

    def assert_prior_unchanged(self):
        for path, raw in self.fx.original_bytes.items():
            self.assertEqual(path.read_bytes(), raw)

    def test_two_exact_reservations_preserve_old_fits_and_holdout_claims(self):
        for ordinal, candidate in enumerate(("MERO", "VOSEN")):
            record, path, sha = self.fx.reserve(candidate)
            raw = Path(path).read_bytes()
            self.assertEqual(record["previous_global_fits"], 2 + ordinal)
            self.assertEqual(record["previous_global_reserved_updates"], 4096 + 2048 * ordinal)
            self.assertEqual(record["updates_reserved"], 2048)
            self.assertIs(record["failure_releases_reservation"], False)
            self.assertEqual(sha, hashlib.sha256(raw).hexdigest())
            self.assertEqual(Path(path).name, "fit-" + sha + ".json")
            self.assertEqual(stat.S_IMODE(Path(path).stat().st_mode), 0o600)
        self.assertEqual(len(self.fx.new_records()), 2)
        self.assertEqual(sum(json.loads(p.read_bytes())["updates_reserved"]
                             for p in self.fx.ledger.glob("fit-*.json")), 8192)
        self.assert_prior_unchanged()
        self.assertFalse((self.fx.ledger / ".allocation-lock").exists())

    def test_same_candidate_can_only_reserve_once(self):
        self.fx.reserve()
        with self.assertRaisesRegex(ValueError, "FIT_ALREADY_RESERVED_NO_RETRY"):
            self.fx.reserve()
        self.assertEqual(len(self.fx.new_records()), 1)

    def test_post_reservation_failure_does_not_refund(self):
        record, path, _ = self.fx.reserve()
        try:
            raise RuntimeError("simulated worker failure before any neural call")
        except RuntimeError:
            pass
        self.assertTrue(Path(path).exists())
        with self.assertRaises(ValueError):
            self.fx.reserve()
        second, _, _ = self.fx.reserve("VOSEN")
        self.assertEqual(second["previous_global_reserved_updates"], 6144)
        self.assertFalse(record["failure_releases_reservation"])

    def test_sixteen_fit_global_ceiling_is_inclusive(self):
        other = self.root / "ceiling"
        other.mkdir()
        fx = Fixture(other, old_fits=13)
        first, _, _ = fx.reserve()
        self.assertEqual(first["previous_global_fits"], 15)
        with self.assertRaisesRegex(ValueError, "GLOBAL_BUDGET_EXHAUSTED"):
            fx.reserve("VOSEN")
        self.assertEqual(len(fx.new_records()), 1)

    def test_32768_update_global_ceiling_is_inclusive(self):
        other = self.root / "ceiling"
        other.mkdir()
        fx = Fixture(other, old_updates=26624)
        first, _, _ = fx.reserve()
        self.assertEqual(first["previous_global_reserved_updates"], 30720)
        with self.assertRaisesRegex(ValueError, "GLOBAL_BUDGET_EXHAUSTED"):
            fx.reserve("VOSEN")
        self.assertEqual(len(fx.new_records()), 1)

    def test_existing_lock_blocks_without_removing_foreign_lock(self):
        lock = self.fx.ledger / ".allocation-lock"
        lock.mkdir()
        with self.assertRaises(FileExistsError):
            self.fx.reserve()
        self.assertTrue(lock.is_dir())
        self.assertEqual(self.fx.new_records(), [])
        self.assert_prior_unchanged()

    def test_simultaneous_same_candidate_has_exactly_one_success(self):
        barrier = threading.Barrier(2)
        def attempt():
            barrier.wait(timeout=3)
            try:
                self.fx.reserve()
                return "reserved"
            except (ValueError, FileExistsError):
                return "rejected"
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(lambda _: attempt(), range(2)))
        self.assertEqual(sorted(outcomes), ["rejected", "reserved"])
        self.assertEqual(len(self.fx.new_records()), 1)
        self.assert_prior_unchanged()

    def test_removed_old_fit_is_not_recreated_or_discounted(self):
        self.fx.priors[0].unlink()
        with self.assertRaises(ValueError):
            self.fx.reserve()
        self.assertFalse(self.fx.priors[0].exists())
        self.assertEqual(self.fx.new_records(), [])

    def test_modified_old_fit_is_rejected(self):
        value = json.loads(self.fx.priors[0].read_bytes())
        value["updates_reserved"] = 1
        self.fx.priors[0].write_bytes(encode(value))
        with self.assertRaisesRegex(ValueError, "PIN_CHANGED"):
            self.fx.reserve()
        self.assertEqual(self.fx.new_records(), [])

    def test_removed_old_holdout_claim_is_rejected(self):
        self.fx.holdouts[0].unlink()
        with self.assertRaises(ValueError):
            self.fx.reserve()
        self.assertEqual(self.fx.new_records(), [])

    def test_missing_holdout_pin_list_is_not_optional(self):
        del self.fx.baseline["preserved_non_fit_records"]
        self.fx.repin_baseline()
        with self.assertRaisesRegex(ValueError, "BOTH_OLD_HOLDOUT_CLAIMS_MUST_REMAIN"):
            self.fx.reserve()
        self.assertEqual(self.fx.new_records(), [])

    def test_duplicate_old_fit_pin_is_rejected(self):
        self.fx.baseline["prior_fit_records"] = [pin(self.fx.priors[0])] * 2
        self.fx.repin_baseline()
        with self.assertRaisesRegex(ValueError, "TWO_COMPLETED_PRIOR_FITS_MUST_REMAIN"):
            self.fx.reserve()

    def test_change_at_lock_acquisition_is_seen_inside_lock(self):
        original_mkdir = Path.mkdir
        target = self.fx.priors[0]
        def acquire(path, *args, **kwargs):
            if path == self.fx.ledger / ".allocation-lock":
                value = json.loads(target.read_bytes())
                value["updates_reserved"] = 1
                target.write_bytes(encode(value))
            return original_mkdir(path, *args, **kwargs)
        with mock.patch.object(Path, "mkdir", new=acquire):
            with self.assertRaisesRegex(ValueError, "PIN_CHANGED"):
                self.fx.reserve()
        self.assertEqual(self.fx.new_records(), [])
        self.assertFalse((self.fx.ledger / ".allocation-lock").exists())

    def test_changed_new_record_cannot_discount_reserved_updates(self):
        _, filename, _ = self.fx.reserve()
        path = Path(filename)
        value = json.loads(path.read_bytes())
        value["updates_reserved"] = 1
        path.write_bytes(encode(value))
        with self.assertRaisesRegex(ValueError, "NEW_ARM_RESERVATION_CONTENT_IDENTITY"):
            self.fx.reserve("VOSEN")
        self.assertEqual(len(self.fx.new_records()), 1)

    def test_rehashed_wrong_update_count_is_rejected_by_schema(self):
        _, filename, _ = self.fx.reserve()
        path = Path(filename)
        value = json.loads(path.read_bytes())
        value["updates_reserved"] = 1
        raw = encode(value)
        path.unlink()
        changed = self.fx.ledger / ("fit-" + hashlib.sha256(raw).hexdigest() + ".json")
        changed.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "EXACT_NEW_ARM_RESERVATION"):
            self.fx.reserve("VOSEN")
        self.assertEqual(len(self.fx.new_records()), 1)

    def test_rehashed_wrong_output_is_rejected_by_provenance(self):
        _, filename, _ = self.fx.reserve()
        path = Path(filename)
        value = json.loads(path.read_bytes())
        value["output"] = str(self.root / "different-output")
        raw = encode(value)
        path.unlink()
        changed = self.fx.ledger / ("fit-" + hashlib.sha256(raw).hexdigest() + ".json")
        changed.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "NEW_ARM_RESERVATION_PROVENANCE"):
            self.fx.reserve("VOSEN")

    def test_protocol_change_does_not_allow_second_identity(self):
        self.fx.reserve()
        with self.assertRaisesRegex(ValueError, "NEW_ARM_IDENTITY_CHANGED"):
            self.fx.reserve("VOSEN", protocol_sha="c" * 64)
        self.assertEqual(len(self.fx.new_records()), 1)

    def test_unreviewed_other_arm_record_fails_closed(self):
        (self.fx.ledger / "fit-other.json").write_bytes(encode({"arm": "other", "updates_reserved": 1}))
        with self.assertRaisesRegex(ValueError, "UNREVIEWED_CONCURRENT_GLOBAL_BUDGET_CHANGE"):
            self.fx.reserve()

    def test_invalid_protocol_sha_rejected_without_allocation(self):
        with self.assertRaisesRegex(ValueError, "FROZEN_PROTOCOL_AND_CORPUS_SHA"):
            self.fx.reserve(protocol_sha="invalid")
        self.assertEqual(self.fx.new_records(), [])

    def test_failed_file_fsync_does_not_release_created_reservation(self):
        with mock.patch.object(MODULE.os, "fsync", side_effect=OSError("injected fsync failure")):
            with self.assertRaises(OSError):
                self.fx.reserve()
        self.assertEqual(len(self.fx.new_records()), 1)
        with self.assertRaisesRegex(ValueError, "FIT_ALREADY_RESERVED_NO_RETRY"):
            self.fx.reserve()
        self.assertFalse((self.fx.ledger / ".allocation-lock").exists())

    def test_failed_directory_fsync_also_does_not_refund(self):
        original = MODULE.os.fsync
        def inject(fd):
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError("injected directory sync failure")
            return original(fd)
        with mock.patch.object(MODULE.os, "fsync", side_effect=inject):
            with self.assertRaises(OSError):
                self.fx.reserve()
        self.assertEqual(len(self.fx.new_records()), 1)
        with self.assertRaisesRegex(ValueError, "FIT_ALREADY_RESERVED_NO_RETRY"):
            self.fx.reserve()

    def test_success_fsyncs_file_and_ledger_directory(self):
        observed = []
        original = MODULE.os.fsync
        def observe(fd):
            observed.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
            return original(fd)
        with mock.patch.object(MODULE.os, "fsync", side_effect=observe):
            self.fx.reserve()
        self.assertEqual(observed, ["file", "dir"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default=str(Path(__file__).with_name("budget.py")))
    parser.add_argument("--report", help="Optional generic JSON report destination")
    args = parser.parse_args()
    source = Path(args.module).resolve()
    source_bytes = source.read_bytes()
    spec = importlib.util.spec_from_file_location("budget_under_independent_review", source)
    MODULE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(MODULE)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BudgetTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    forbidden = [name for name in ("torch", "numpy", "onnxruntime", "transformers") if name in sys.modules]
    report = {"schema": "kws-weak-phone-independent-budget-fixture-review-v1",
              "tested_code": {"path": str(source), "bytes": len(source_bytes),
                              "sha256": hashlib.sha256(source_bytes).hexdigest()},
              "test_code": pin(Path(__file__).resolve()), "tests_run": result.testsRun,
              "failures": [{"test": str(test), "traceback": trace} for test, trace in result.failures],
              "errors": [{"test": str(test), "traceback": trace} for test, trace in result.errors],
              "passed": result.wasSuccessful() and not forbidden,
              "production_ledger_opened_by_tests": False, "production_ledger_modified": False,
              "forbidden_numeric_modules_imported": forbidden, "neural_calls": 0,
              "real_audio_reads": 0, "model_weight_reads": 0,
              "scope": "Temporary JSON ledger fixtures only; no NN or acoustic execution"}
    if args.report:
        Path(args.report).write_bytes(encode(report))
    print(json.dumps({"passed": report["passed"], "tests_run": result.testsRun, "neural_calls": 0,
                      "tested_code_sha256": report["tested_code"]["sha256"]}, sort_keys=True))
    raise SystemExit(0 if report["passed"] else 1)
