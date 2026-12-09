"""Streaming-context allocation tests: temporary metadata fixtures only, zero NN."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.english_kws_v7.streaming_context import budget as b

PROTOCOL_SHA, CORPUS_SHA = "1" * 64, "2" * 64


def pin(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": b.sha(path)}


def write_json(path, value):
    path.write_bytes(b.canonical(value))
    return pin(path)


class Fixture:
    def __init__(self, root, historical_fits=0, historical_updates=0):
        self.root = root
        self.ledger = root / "ledger"
        self.ledger.mkdir()
        self.audit = {"schema": "kws-dualwakeword-global-budget-audit-v1", "ledger_absolute_path": str(self.ledger),
                      "global_max_fits": 16, "global_max_updates": 32768,
                      "historical_target_fits": historical_fits, "historical_target_updates": historical_updates}
        self.audit_pin = write_json(root / "audit.json", self.audit)
        prior = []
        for arm_index, (arm, seeds) in enumerate(b.PRIOR_SEEDS.items()):
            for index, (candidate, seed) in enumerate(seeds.items()):
                previous = 2 * arm_index + index
                value = {"arm": arm, "candidate": candidate, "seed": seed, "seed_index": 0,
                    "training_protocol_sha256": str(3 + min(arm_index, 4)) * 64, "corpus_sha256": "7" * 64,
                    "updates_reserved": 2048, "global_budget_audit_sha256": self.audit_pin["sha256"],
                    "output": str(root / f"old-{arm_index}-{candidate}"),
                    "previous_global_fits": historical_fits + previous,
                    "previous_global_reserved_updates": historical_updates + 2048 * previous}
                if arm in b.PRIOR_CANONICAL_SCHEMAS:
                    value.update(schema=b.PRIOR_CANONICAL_SCHEMAS[arm], automatic_retries=0,
                                 failure_releases_reservation=False, budget_baseline_sha256="8" * 64)
                    if arm in b.PRIOR_CONTRASTS:
                        value["contrast"] = b.PRIOR_CONTRASTS[arm]
                    name = hashlib.sha256(b.canonical(value)).hexdigest()
                else:
                    name = hashlib.sha256(("original-legacy-name-" + candidate).encode()).hexdigest()
                prior.append(write_json(self.ledger / ("fit-" + name + ".json"), value))
        claims = [write_json(self.ledger / ("holdout-" + candidate + ".json"), {
            "schema": "kws-weak-holdout-once-v2", "arm": "W1R-short-input-native-pcm-v2",
            "candidate": candidate, "retry_allowed": False, "no_payload_path": True}) for candidate in b.SEEDS]
        self.baseline_path = root / "baseline.json"
        self.baseline = {"schema": b.BASELINE_SCHEMA, "global_ledger": str(self.ledger),
            "global_budget_audit": self.audit_pin, "prior_fit_records": prior,
            "prior_fits": 12, "prior_reserved_updates": 24576, "preserved_non_fit_records": claims}
        self.protocol = {"schema": b.PROTOCOL_SCHEMA, "arm": b.GROUP_ARM, "global_ledger": str(self.ledger),
            "global_budget_audit": self.audit_pin, "budget_baseline": write_json(self.baseline_path, self.baseline),
            "train_dataset": {"sha256": CORPUS_SHA},
            "training": {"seeds": dict(b.SEEDS), "updates_per_fit": 2048, "max_fits": 4},
            "contrasts": {name: {"arm": arm} for name, arm in b.ARMS.items()},
            "output_directories": {name: {candidate: str(root / "new" / name / candidate.lower()) for candidate in b.SEEDS} for name in b.ARMS}}

    def repin_baseline(self):
        self.protocol["budget_baseline"] = write_json(self.baseline_path, self.baseline)

    def reserve(self, contrast="W7", candidate="MERO", protocol_sha=PROTOCOL_SHA, corpus_sha=CORPUS_SHA):
        return b.reserve_fit(self.protocol, protocol_sha, corpus_sha, contrast, candidate,
                             self.protocol["output_directories"][contrast][candidate])

    def new_records(self):
        return {p.name: json.loads(p.read_bytes()) for p in self.ledger.glob("fit-*.json")
                if json.loads(p.read_bytes()).get("arm") in b.ARMS.values()}

    def redeclare_prior(self, index, change, canonical_name=True, suffix=b""):
        old = Path(self.baseline["prior_fit_records"][index]["path"])
        value = json.loads(old.read_bytes())
        change(value)
        raw = b.canonical(value) + suffix
        path = self.ledger / ("fit-" + hashlib.sha256(raw).hexdigest() + ".json") if canonical_name else old
        path.write_bytes(raw)
        if path != old:
            old.unlink()
        self.baseline["prior_fit_records"][index] = pin(path)
        self.repin_baseline()

    def rewrite_new(self, path, value):
        raw = b.canonical(value)
        destination = self.ledger / ("fit-" + hashlib.sha256(raw).hexdigest() + ".json")
        destination.write_bytes(raw)
        if destination != Path(path):
            Path(path).unlink()


class StreamingContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="streaming-context-budget-fixture-")
        self.root = Path(self.temp.name)
        self.fixture = Fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def fresh(self, name, *args):
        root = self.root / name
        root.mkdir()
        return Fixture(root, *args)

    def assert_no_new(self, fixture=None):
        fixture = fixture or self.fixture
        self.assertEqual(fixture.new_records(), {})
        self.assertFalse((fixture.ledger / ".allocation-lock").exists())

    def test_readonly_twelve_prior_and_legacy_filenames(self):
        before = {p.name: p.read_bytes() for p in self.fixture.ledger.iterdir()}
        ledger, audit, prior = b.validate_baseline(self.fixture.protocol)
        self.assertEqual(ledger, self.fixture.ledger)
        self.assertEqual(len(prior), 12)
        self.assertEqual(sum(v["updates_reserved"] for v in prior.values()), 24576)
        self.assertEqual({p.name: p.read_bytes() for p in ledger.iterdir()}, before)
        self.assertTrue(all(x["sha256"] not in Path(x["path"]).name for x in self.fixture.baseline["prior_fit_records"][:2]))
        self.assertEqual(audit["global_max_fits"], 16)

    def test_all_four_pairs_once_and_global_16_32768(self):
        before = {p.name: p.read_bytes() for p in self.fixture.ledger.iterdir()}
        pairs = [("W7", "MERO"), ("W8", "MERO"), ("W7", "VOSEN"), ("W8", "VOSEN")]
        for index, (contrast, candidate) in enumerate(pairs):
            value, path, digest = self.fixture.reserve(contrast, candidate)
            self.assertEqual(value["arm"], b.ARMS[contrast])
            self.assertEqual(value["contrast"], contrast)
            self.assertEqual(value["seed"], b.SEEDS[candidate])
            self.assertEqual(value["previous_global_fits"], 12 + index)
            self.assertEqual(value["previous_global_reserved_updates"], 24576 + 2048 * index)
            self.assertEqual(Path(path).read_bytes(), b.canonical(value))
            self.assertEqual(Path(path).name, "fit-" + digest + ".json")
            self.assertEqual(stat.S_IMODE(Path(path).stat().st_mode), 0o600)
        values = [json.loads(p.read_bytes()) for p in self.fixture.ledger.glob("fit-*.json")]
        self.assertEqual(len(values), 16)
        self.assertEqual(sum(v["updates_reserved"] for v in values), 32768)
        self.assertTrue(all((self.fixture.ledger / name).read_bytes() == raw for name, raw in before.items()))
        with self.assertRaisesRegex(ValueError, "FIT_ALREADY_RESERVED_NO_RETRY"):
            self.fixture.reserve("W7", "MERO")

    def test_failure_retains_reservation_but_other_contrast_same_seed_allowed(self):
        self.fixture.reserve()
        output = Path(self.fixture.protocol["output_directories"]["W7"]["MERO"])
        output.mkdir(parents=True)
        write_json(output / "FAILED.json", {"fixture_only": True})
        with self.assertRaisesRegex(ValueError, "FIT_ALREADY_RESERVED_NO_RETRY"):
            self.fixture.reserve()
        other, _, _ = self.fixture.reserve("W8", "MERO")
        self.assertEqual(other["seed"], 76001)
        self.assertEqual(len(self.fixture.new_records()), 2)

    def test_every_baseline_pin_rechecked_under_allocation_lock(self):
        original, seen = b.pinned, []
        def locked(item):
            self.assertTrue((self.fixture.ledger / ".allocation-lock").is_dir())
            seen.append(item["path"])
            return original(item)
        with mock.patch.object(b, "pinned", side_effect=locked):
            self.fixture.reserve()
        required = [self.fixture.audit_pin, self.fixture.protocol["budget_baseline"]]
        required += self.fixture.baseline["prior_fit_records"] + self.fixture.baseline["preserved_non_fit_records"]
        self.assertTrue({x["path"] for x in required} <= set(seen))

    def test_file_and_ledger_directory_fsync(self):
        kinds, original = [], os.fsync
        def sync(fd):
            kinds.append("dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
            return original(fd)
        with mock.patch.object(b.os, "fsync", side_effect=sync):
            self.fixture.reserve()
        self.assertEqual(kinds, ["file", "dir"])

    def test_fsync_failure_is_consumed_not_refunded(self):
        with mock.patch.object(b.os, "fsync", side_effect=OSError("fixture failure")):
            with self.assertRaises(OSError):
                self.fixture.reserve()
        self.assertEqual(len(self.fixture.new_records()), 1)
        self.assertFalse((self.fixture.ledger / ".allocation-lock").exists())
        with self.assertRaisesRegex(ValueError, "FIT_ALREADY_RESERVED_NO_RETRY"):
            self.fixture.reserve()

    def test_prior_pin_tamper_and_removal_block(self):
        for index, remove in enumerate((False, True)):
            f = self.fresh(f"old-pin-{index}")
            path = Path(f.baseline["prior_fit_records"][6]["path"])
            if remove:
                path.unlink()
            else:
                path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                f.reserve()
            self.assert_no_new(f)

    def test_holdout_metadata_pins_tamper_and_missing_are_rejected(self):
        path = Path(self.fixture.baseline["preserved_non_fit_records"][0]["path"])
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "PIN_CHANGED"):
            self.fixture.reserve()
        self.assert_no_new()
        f = self.fresh("missing-holdout")
        f.baseline["preserved_non_fit_records"].pop()
        f.repin_baseline()
        with self.assertRaisesRegex(ValueError, "BOTH_OLD_HOLDOUT"):
            f.reserve()
        self.assert_no_new(f)

    def test_exact_twelve_prior_and_totals_required(self):
        for index, change in enumerate((lambda v: v["prior_fit_records"].pop(),
                                        lambda v: v.update(prior_reserved_updates=12288),
                                        lambda v: v.update(prior_fits=6))):
            f = self.fresh(f"totals-{index}")
            change(f.baseline); f.repin_baseline()
            with self.assertRaises(ValueError):
                f.reserve()
            self.assert_no_new(f)

    def test_duplicate_prior_pin_cannot_be_redeclared(self):
        self.fixture.baseline["prior_fit_records"][7] = self.fixture.baseline["prior_fit_records"][6]
        self.fixture.repin_baseline()
        with self.assertRaisesRegex(ValueError, "DISTINCT_ORIGINAL_FIT_PATH"):
            self.fixture.reserve()
        self.assert_no_new()

    def test_w4_exact_schema_and_failure_policy(self):
        changes = [lambda v: v.update(schema="wrong"), lambda v: v.update(extra=True),
                   lambda v: v.pop("budget_baseline_sha256"), lambda v: v.update(automatic_retries=1),
                   lambda v: v.update(failure_releases_reservation=True), lambda v: v.update(seed_index=False),
                   lambda v: v.update(previous_global_fits=False)]
        for index, change in enumerate(changes):
            f = self.fresh(f"w4-schema-{index}")
            f.redeclare_prior(6, change)
            with self.assertRaisesRegex(ValueError, "ORIGINAL_W4_EXACT_RESERVATION_SCHEMA"):
                f.reserve()
            self.assert_no_new(f)

    def test_w4_canonical_bytes_and_content_filename_required(self):
        for index, filename, suffix in ((0, True, b" "), (1, False, b"")):
            f = self.fresh(f"w4-canonical-{index}")
            f.redeclare_prior(6, lambda v: v.update(training_protocol_sha256="a" * 64), filename, suffix)
            with self.assertRaisesRegex(ValueError, "ORIGINAL_W4_CANONICAL_RESERVATION"):
                f.reserve()
            self.assert_no_new(f)

    def test_w4_sequence_and_pair_identity_cannot_be_redeclared(self):
        changes = [lambda v: v.update(previous_global_fits=4, previous_global_reserved_updates=8192),
                   lambda v: v.update(training_protocol_sha256="a" * 64),
                   lambda v: v.update(corpus_sha256="a" * 64),
                   lambda v: v.update(budget_baseline_sha256="a" * 64),
                   lambda v: v.update(seed=76003), lambda v: v.update(candidate="VOSEN", seed=76002)]
        for index, change in enumerate(changes):
            f = self.fresh(f"w4-identity-{index}")
            f.redeclare_prior(6, change)
            with self.assertRaises(ValueError):
                f.reserve()
            self.assert_no_new(f)

    def test_w5_w6_exact_schema_contrast_and_failure_policy(self):
        changes = [lambda v: v.update(schema="wrong"), lambda v: v.pop("contrast"),
                   lambda v: v.update(contrast="W6"), lambda v: v.update(extra=True),
                   lambda v: v.update(automatic_retries=1),
                   lambda v: v.update(failure_releases_reservation=True),
                   lambda v: v.update(seed_index=False),
                   lambda v: v.update(previous_global_fits=False)]
        for index, change in enumerate(changes):
            f = self.fresh(f"w5-schema-{index}")
            f.redeclare_prior(8, change)
            with self.assertRaisesRegex(ValueError, "ORIGINAL_W5_EXACT_RESERVATION_SCHEMA"):
                f.reserve()
            self.assert_no_new(f)
        f = self.fresh("w6-wrong-contrast")
        f.redeclare_prior(10, lambda v: v.update(contrast="W5"))
        with self.assertRaisesRegex(ValueError, "ORIGINAL_W6_EXACT_RESERVATION_SCHEMA"):
            f.reserve()
        self.assert_no_new(f)

    def test_w5_w6_canonical_bytes_and_filenames_required(self):
        for index, prior_index, filename, suffix in ((0, 8, True, b" "),
                                                    (1, 10, False, b"")):
            f = self.fresh(f"joint-canonical-{index}")
            f.redeclare_prior(prior_index, lambda v: v.update(training_protocol_sha256="a" * 64),
                              filename, suffix)
            with self.assertRaisesRegex(ValueError, "ORIGINAL_W[56]_CANONICAL_RESERVATION"):
                f.reserve()
            self.assert_no_new(f)

    def test_w5_w6_shared_protocol_baseline_and_gapfree_sequence(self):
        changes = [lambda v: v.update(training_protocol_sha256="a" * 64),
                   lambda v: v.update(corpus_sha256="a" * 64),
                   lambda v: v.update(budget_baseline_sha256="a" * 64),
                   lambda v: v.update(previous_global_fits=4, previous_global_reserved_updates=8192)]
        for index, change in enumerate(changes):
            f = self.fresh(f"joint-identity-{index}")
            f.redeclare_prior(10, change)
            with self.assertRaisesRegex(ValueError, "PRIOR_W5_W6_SHARED_"):
                f.reserve()
            self.assert_no_new(f)
        f = self.fresh("joint-output-alias")
        old = json.loads(Path(f.baseline["prior_fit_records"][8]["path"]).read_bytes())
        f.redeclare_prior(10, lambda v: v.update(output=old["output"] + "/../" + Path(old["output"]).name))
        with self.assertRaisesRegex(ValueError, "PRIOR_W5_W6_SHARED_IDENTITY_CHANGED"):
            f.reserve()
        self.assert_no_new(f)

    def test_w5_w6_original_interleaving_and_failed_fit_are_preserved(self):
        for index, previous in ((8, 8), (9, 10), (10, 9), (11, 11)):
            self.fixture.redeclare_prior(index, lambda v, p=previous: v.update(
                previous_global_fits=p, previous_global_reserved_updates=2048 * p))
        prior = json.loads(Path(self.fixture.baseline["prior_fit_records"][10]["path"]).read_bytes())
        output = Path(prior["output"])
        output.mkdir()
        write_json(output / "FAILED.json", {"fixture_only": True})
        before = {p.name: p.read_bytes() for p in self.fixture.ledger.iterdir()}
        value, _, _ = self.fixture.reserve()
        self.assertEqual((value["previous_global_fits"], value["previous_global_reserved_updates"]), (12, 24576))
        self.assertTrue(all((self.fixture.ledger / name).read_bytes() == raw for name, raw in before.items()))

    def test_prior_failure_still_counts(self):
        old = json.loads(Path(self.fixture.baseline["prior_fit_records"][6]["path"]).read_bytes())
        output = Path(old["output"]); output.mkdir()
        write_json(output / "FAILED.json", {"fixture_only": True})
        value, _, _ = self.fixture.reserve()
        self.assertEqual((value["previous_global_fits"], value["previous_global_reserved_updates"]), (12, 24576))

    def test_unknown_fit_and_nonfit_entries_rejected(self):
        path = self.fixture.ledger / ("fit-" + "f" * 64 + ".json")
        write_json(path, {"arm": "foreign", "updates_reserved": 2048})
        with self.assertRaisesRegex(ValueError, "UNREVIEWED_CONCURRENT"):
            self.fixture.reserve()
        path.unlink()
        write_json(self.fixture.ledger / "unreviewed.json", {"fixture": True})
        with self.assertRaisesRegex(ValueError, "UNREVIEWED_LEDGER_ENTRY"):
            self.fixture.reserve()
        self.assert_no_new()

    def test_new_noncanonical_bytes_rejected(self):
        _, path, _ = self.fixture.reserve()
        Path(path).write_bytes(Path(path).read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "CONTENT_IDENTITY"):
            self.fixture.reserve("W8", "MERO")
        self.assertEqual(len(self.fixture.new_records()), 1)

    def test_new_record_arm_contrast_seed_and_policy_are_bound(self):
        changes = [lambda v: v.update(contrast="W8"), lambda v: v.update(seed=76003),
                   lambda v: v.update(seed_index=False), lambda v: v.update(automatic_retries=False),
                   lambda v: v.update(failure_releases_reservation=True), lambda v: v.update(extra=True),
                   lambda v: v.update(schema="wrong"), lambda v: v.update(updates_reserved=4096),
                   lambda v: v.update(budget_baseline_sha256="a" * 64)]
        for index, change in enumerate(changes):
            f = self.fresh(f"new-record-{index}")
            value, path, _ = f.reserve()
            change(value); f.rewrite_new(path, value)
            with self.assertRaises(ValueError):
                f.reserve("W8", "VOSEN")
            self.assertEqual(len(f.new_records()), 1)

    def test_new_gapfree_global_sequence_required(self):
        value, path, _ = self.fixture.reserve()
        value["previous_global_fits"] = 0
        self.fixture.rewrite_new(path, value)
        with self.assertRaisesRegex(ValueError, "RESERVATION_SEQUENCE_CHANGED"):
            self.fixture.reserve("W8", "MERO")

    def test_protocol_dataset_identity_cannot_change_across_contrasts(self):
        self.fixture.reserve()
        with self.assertRaisesRegex(ValueError, "NEW_CONTRAST_IDENTITY_CHANGED"):
            self.fixture.reserve("W8", "MERO", protocol_sha="a" * 64)
        self.fixture.protocol["train_dataset"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "NEW_CONTRAST_IDENTITY_CHANGED"):
            self.fixture.reserve("W8", "MERO", corpus_sha="b" * 64)

    def test_exact_study_pairs_seed_and_limits_required(self):
        original = deepcopy(self.fixture.protocol)
        changes = [lambda v: v.update(schema="old"), lambda v: v.update(arm=b.ARMS["W7"]),
                   lambda v: v["training"]["seeds"].update(MERO=76003),
                   lambda v: v["training"].update(updates_per_fit=4096),
                   lambda v: v["training"].update(max_fits=5),
                   lambda v: v["contrasts"]["W8"].update(arm=b.ARMS["W7"]),
                   lambda v: v["output_directories"].pop("W8")]
        for change in changes:
            self.fixture.protocol = deepcopy(original); change(self.fixture.protocol)
            with self.assertRaises(ValueError):
                self.fixture.reserve()
            self.assert_no_new()

    def test_four_output_paths_distinct_canonical_and_no_old_reuse(self):
        p = self.fixture.protocol
        p["output_directories"]["W8"]["MERO"] = p["output_directories"]["W7"]["MERO"]
        with self.assertRaisesRegex(ValueError, "FOUR_DISTINCT"):
            self.fixture.reserve()
        f = self.fresh("alias")
        f.protocol["output_directories"]["W8"]["MERO"] += "/../mero"
        with self.assertRaisesRegex(ValueError, "FOUR_DISTINCT"):
            f.reserve()
        f = self.fresh("reuse-old")
        old = json.loads(Path(f.baseline["prior_fit_records"][6]["path"]).read_bytes())
        f.protocol["output_directories"]["W8"]["VOSEN"] = old["output"]
        with self.assertRaisesRegex(ValueError, "NO_OLD_ARM_OUTPUT_REUSE"):
            f.reserve()
        self.assert_no_new(f)

    def test_global_caps_include_history(self):
        for index, values in enumerate(((4, 0), (0, 8192))):
            f = self.fresh(f"global-cap-{index}", *values)
            with self.assertRaisesRegex(ValueError, "GLOBAL_BUDGET_EXHAUSTED"):
                f.reserve()
            self.assert_no_new(f)

    def test_symlinked_prior_pin_rejected(self):
        path = Path(self.fixture.baseline["prior_fit_records"][0]["path"])
        backup = self.root / "backup.json"
        path.rename(backup); path.symlink_to(backup)
        with self.assertRaisesRegex(ValueError, "REGULAR_ABSOLUTE_PIN"):
            self.fixture.reserve()
        self.assert_no_new()

    def test_existing_lock_is_never_removed_or_retried(self):
        lock = self.fixture.ledger / ".allocation-lock"
        lock.mkdir()
        with self.assertRaises(FileExistsError):
            self.fixture.reserve()
        self.assertTrue(lock.is_dir())
        self.assertEqual(self.fixture.new_records(), {})

    def test_concurrent_allocator_cannot_enter_held_lock(self):
        acquired, release = threading.Event(), threading.Event()
        original = b.validate_baseline
        def holding(protocol):
            acquired.set()
            self.assertTrue(release.wait(timeout=5))
            return original(protocol)
        with mock.patch.object(b, "validate_baseline", side_effect=holding):
            with ThreadPoolExecutor(max_workers=1) as executor:
                first = executor.submit(self.fixture.reserve, "W7", "MERO")
                try:
                    self.assertTrue(acquired.wait(timeout=5))
                    with self.assertRaises(FileExistsError):
                        self.fixture.reserve("W8", "MERO")
                finally:
                    release.set()
                first.result(timeout=5)
        self.assertEqual(len(self.fixture.new_records()), 1)
        self.assertFalse((self.fixture.ledger / ".allocation-lock").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
