"""Risk tests for source/role isolation, missing evidence, budgets and real pack math.

All waveforms/logits here are algorithm fixtures, never pronunciation evidence.
"""
import copy
import itertools
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7/exploration"))
import common
import source_evidence as evidence
import snapshot
import train as exploration
sys.path.insert(0, str(ROOT / "tests"))
from test_kws_e1_frozen_rule_diagnostic import FrozenRuleDiagnosticTests


class E1FrozenRuleInterpreterModes(unittest.TestCase):
    def test_frozen_rule_diagnostics_under_optimized_interpreters(self):
        script = ROOT / "tests/test_kws_e1_frozen_rule_diagnostic.py"
        for mode in ("-O", "-OO"):
            completed = subprocess.run(
                [sys.executable, mode, "-B", str(script)],
                check=False, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(
                completed.returncode, 0,
                f"{mode} E1 diagnostics failed:\\n{completed.stdout}\\n{completed.stderr}",
            )


def row(ident, source, role="train", ancestors=None):
    return {"row_id": ident, "source_id": source, "engine_family": "same-engine",
            "ancestor_ids": ancestors or [source], "role": role, "condition_id": "MERO"}


def rules():
    return {"schema": "kws-exploration-acoustic-rule-v1", "phones": evidence.PHONES,
            "evaluator_sha256": {name: common.digest((evidence.HERE / name).read_bytes())
                                 for name in ("source_evidence.py", "common.py")},
            "asr_use": "diagnostic_only", "human_gold": False, "promotion_allowed": False,
            "observer_model_identity_sha256": {p: common.digest(p.encode()) for p in common.PROVIDERS},
            "vocab_sha256": "1" * 64,
            "thresholds": {"min_logp_per_frame": -1, "min_margin_per_frame": .015,
                           "min_phone_posterior": .55, "min_phone_frames": 1},
            "open_phones": {"OPEN_HEY": ["heɪðɛr"], "OPEN_PLAIN": ["həloʊ"], "HEY": ["heɪ"], "PARTIAL": ["heɪmɛ"]}}


def frozen_release_fixture(directory):
    """Explicitly trusted algorithm-only release; never source qualification data."""
    all_rows, arm_keys = [], {arm: [] for arm in snapshot.ARMS}
    for role, sources, repeats, prefix in (("train", 8, 16, "volume"),
                                           ("train", 16, 2, "voices"),
                                           ("development", 4, 4, "dev")):
        for source in range(sources):
            for condition in common.CONDITIONS:
                for repeat in range(repeats):
                    ident = f"{prefix}-{source}-{condition}-{repeat}"
                    record = row(ident, f"{role}-{source}", role)
                    record.update(condition_id=condition, engine_family=f"engine-{source % 2}")
                    all_rows.append(record)
                    selected = (tuple(snapshot.ARMS) if role == "development" else
                                ("L4",) if prefix == "voices" else
                                tuple(arm for arm, maximum in (("L1", 1), ("L2", 4), ("L3", 16)) if repeat < maximum))
                    for arm in selected:
                        arm_keys[arm].append(ident)
    design = {"rows": all_rows, "arms": arm_keys}
    chosen = snapshot.validate_learning_design(design)["L1"]
    root = directory / "snapshot"
    root.mkdir()
    (root / "pcm").mkdir()
    evidence_rows, rows, files = {}, [], []
    for index, metadata in enumerate(chosen):
        ident, condition = metadata["row_id"], metadata["condition_id"]
        observed = {"decision": condition, "evidence_status": {
            c: "SUPPORTED_TARGET" if c == condition else "SUPPORTED_NON_TARGET" for c in common.CANDIDATES}}
        evidence_rows[ident] = observed
        # Distinct deterministic PCM prevents an accidental cross-role fixture alias.
        raw = (index + 1).to_bytes(2, "little") * 6400
        name = f"pcm/{index:04d}.pcm"
        (root / name).write_bytes(raw)
        pcm_sha = common.digest(raw)
        files.append({"path": name, "sha256": pcm_sha, "bytes": len(raw)})
        rows.append({**metadata, "pcm_path": name, "pcm_sha256": pcm_sha, "pcm_samples": 6400,
                     "label": int(condition == "MERO"), "evidence_status": observed["evidence_status"]["MERO"],
                     "evidence_sha256": common.object_hash(observed)})
    qualification = {"schema": "kws-exploration-source-qualification-v1", "passed": True,
                     "promotion_allowed": False, "evidence_rule_sha256": common.object_hash(rules()),
                     "study_id": "algorithm-fixture"}
    qualification["qualification_id"] = common.object_hash(qualification)
    manifest = {"schema": "kws-exploration-training-snapshot-v1", "candidate": "MERO", "arm": "L1",
                "source_qualification_id": qualification["qualification_id"],
                "evidence_rule_sha256": qualification["evidence_rule_sha256"],
                "source_corpus_sha256": common.object_hash(design), "planned_rows": 288, "unknown_rows": 0,
                "rows": rows, "files": files, "promotion_allowed": False, "label_kind": "machine-silver",
                "calibration_pcm_opened": False, "locked_test_pcm_opened": False}
    common.write_once(root / "MANIFEST.json", manifest)
    common.write_once(root / "QUALIFICATION.json", qualification)
    seal = {"schema": "kws-exploration-snapshot-seal-v1",
            "manifest_sha256": common.digest((root / "MANIFEST.json").read_bytes()),
            "qualification_sha256": common.digest((root / "QUALIFICATION.json").read_bytes())}
    common.write_once(root / "SNAPSHOT.json", seal)
    release = {"schema": "kws-exploration-training-release-v1", "candidate": "MERO", "arm": "L1",
               "study_id": "algorithm-fixture", "qualification": qualification,
               "snapshot_sha256": common.digest((root / "SNAPSHOT.json").read_bytes()),
               "evidence_rule_sha256": manifest["evidence_rule_sha256"],
               "source_corpus_sha256": manifest["source_corpus_sha256"], "learning_design": design,
               "evidence": evidence_rows, "promotion_allowed": False}
    release_path = directory / "external-release.json"
    common.write_once(release_path, release)
    return root, release_path, common.digest(release_path.read_bytes())


class EvidenceTests(unittest.TestCase):
    def test_exact_ctc_matches_exhaustive_raw_id_paths(self):
        labels = ["", "", "a", "a", "aa", "b"]
        rng = np.random.default_rng(341)
        logits = rng.normal(size=(4, len(labels)))
        lp = logits - logsumexp(logits, axis=1, keepdims=True)
        totals = {}
        for path in itertools.product(range(len(labels)), repeat=4):
            text = "".join(labels[k] for k, _ in itertools.groupby(path))
            totals[text] = totals.get(text, 0) + np.exp(sum(lp[t, k] for t, k in enumerate(path)))
        for text, probability in totals.items():
            self.assertAlmostEqual(np.exp(evidence.exact_logp(lp, labels, text)), probability, places=12)

    def test_transitive_clone_ancestry_cannot_cross_roles(self):
        with self.assertRaisesRegex(ValueError, "CROSS_SPLIT"):
            common.verify_lineage([row("a", "s1", ancestors=["root"]),
                                   row("b", "s2", "development", ["root", "clone-b"])])
        with self.assertRaisesRegex(ValueError, "CROSS_SPLIT"):
            common.verify_lineage([row("a", "s1", ancestors=["a", "bridge"]),
                                   row("b", "s2", ancestors=["bridge", "b"]),
                                   row("c", "s3", "locked_test", ["b"])])

    def test_engine_shared_does_not_merge_unrelated_voice_roots(self):
        groups = common.verify_lineage([row("a", "s1"), row("b", "s2", "development")])
        self.assertNotEqual(groups["a"], groups["b"])

    def test_pcm_duplicate_links_roles(self):
        rows = [row("a", "s1"), row("b", "s2", "development")]
        for item in rows:
            item["pcm_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "CROSS_SPLIT"):
            common.verify_lineage(rows)

    def test_missing_registration_cannot_admit_negative_labels(self):
        corpus = {"schema": "kws-exploration-corpus-v1", "evidence_rule_sha256": common.object_hash(rules()),
                  "rows": [row("one", "source")]}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "REGISTERED_GENERATION_PLANS"):
                evidence.evaluate_corpus(temp, corpus, rules())

    def test_strong_free_decode_supports_only_observed_candidate(self):
        symbols = sorted(set("".join(evidence.PHONES.values()) + "həloʊðɛr"))
        vocab = {"<%d>" % i: i for i in range(4)} | {s: i + 4 for i, s in enumerate(symbols)}
        for candidate in common.CANDIDATES:
            sequence = evidence.PHONES[candidate]
            logits = np.full((2 * len(sequence), len(vocab)), -20.0)
            for index, symbol in enumerate(sequence):
                logits[2 * index, vocab[symbol]] = 20
                logits[2 * index + 1, 0] = 20
            actual = evidence.classify_logits(logits, vocab, rules())
            self.assertEqual(actual["decision"], candidate)
            self.assertEqual(actual["evidence_status"][candidate], "SUPPORTED_TARGET")
        blank = np.zeros((30, len(vocab)))
        self.assertEqual(set(evidence.classify_logits(blank, vocab, rules())["evidence_status"].values()), {"UNKNOWN"})

    def test_confirmation_coverage_cannot_hide_unknown_or_false_target(self):
        rows, results = [], {}
        for engine in range(2):
            for voice in range(6):
                for condition in common.CONDITIONS:
                    for repetition in range(2):
                        key = f"{engine}-{voice}-{condition}-{repetition}"
                        record = row(key, f"{engine}-{voice}", "confirmation")
                        record.update(condition_id=condition, engine_family=str(engine))
                        rows.append(record)
                        results[key] = {"decision": condition, "evidence_status": {c: "SUPPORTED_TARGET" if c == condition else "SUPPORTED_NON_TARGET"
                                                            for c in common.CANDIDATES}}
        self.assertTrue(evidence.confirmation_gate(rows, results)["passed"])
        collapsed = copy.deepcopy(results)
        for key in collapsed:
            if collapsed[key]["decision"] not in common.CANDIDATES:
                collapsed[key]["decision"] = "HEY"
        self.assertFalse(evidence.confirmation_gate(rows, collapsed)["passed"])
        negative = next(r["row_id"] for r in rows if r["condition_id"] == "MIRO")
        results[negative]["evidence_status"]["MERO"] = "SUPPORTED_TARGET"
        self.assertFalse(evidence.confirmation_gate(rows, results)["passed"])
        with self.assertRaisesRegex(ValueError, "288"):
            evidence.confirmation_gate(rows[:-1], results)

    def test_all_source_cells_are_required_before_snapshot(self):
        with self.assertRaisesRegex(ValueError, "DENOMINATOR"):
            snapshot.validate_design([row("x", "s1")], "L1")

    def test_admitted_hard_negatives_require_the_actual_registered_condition(self):
        rows, results = [], {}
        for role in ("train", "development"):
            for condition in common.CONDITIONS:
                ident = role + condition
                record = row(ident, role, role)
                record["condition_id"] = condition
                rows.append(record)
                decision = condition if condition in common.CANDIDATES else "HEY"
                results[ident] = {"decision": decision, "evidence_status": {
                    c: "SUPPORTED_TARGET" if c == decision else "SUPPORTED_NON_TARGET" for c in common.CANDIDATES}}
        for candidate in common.CANDIDATES:
            with self.assertRaisesRegex(ValueError, "ALL_NEGATIVE_CONDITIONS"):
                snapshot.validate_admitted(rows, results, candidate)

    def test_learning_design_counts_independent_ancestry_and_fixed_engines(self):
        with tempfile.TemporaryDirectory() as temp:
            _, release, _ = frozen_release_fixture(Path(temp))
            design = common.read_json(release)["learning_design"]
        renamed_clones = copy.deepcopy(design)
        for record in renamed_clones["rows"]:
            if record["role"] == "train":
                record["ancestor_ids"] = ["same-voice-renamed-eight-times"]
        with self.assertRaisesRegex(ValueError, "INDEPENDENT_VOICE_ANCESTRY"):
            snapshot.validate_learning_design(renamed_clones)
        swapped_engine = copy.deepcopy(design)
        swapped_engine["rows"][0]["engine_family"] = "unconfirmed-engine"
        with self.assertRaisesRegex(ValueError, "FIXED_ENGINE_PER_SOURCE"):
            snapshot.validate_learning_design(swapped_engine)

    def test_self_sealed_snapshot_needs_an_independent_external_release_pin(self):
        with tempfile.TemporaryDirectory() as temp:
            root, release, pin = frozen_release_fixture(Path(temp))
            # A self-hashed passed=true document cannot grant itself admission.
            with self.assertRaisesRegex(ValueError, "EXTERNAL_FROZEN_TRAINING_RELEASE_PIN"):
                snapshot.verify_snapshot(root, "MERO")
            with self.assertRaisesRegex(ValueError, "EXTERNAL_FROZEN_TRAINING_RELEASE_PIN"):
                snapshot.verify_snapshot(root, "MERO", release_path=release)
            with self.assertRaisesRegex(ValueError, "EXTERNAL_TRAINING_RELEASE_CHANGED"):
                snapshot.verify_snapshot(root, "MERO", release_path=release, release_sha256="f" * 64)
            verified, _ = snapshot.verify_snapshot(root, "MERO", release_path=release, release_sha256=pin)
            self.assertEqual(len(verified["rows"]), 288)
            # Rehashing every local snapshot document still cannot change its external admission.
            manifest = common.read_json(root / "MANIFEST.json")
            manifest["rows"][0]["evidence_sha256"] = "a" * 64
            (root / "MANIFEST.json").write_bytes(common.canonical(manifest) + b"\n")
            seal = common.read_json(root / "SNAPSHOT.json")
            seal["manifest_sha256"] = common.digest((root / "MANIFEST.json").read_bytes())
            (root / "SNAPSHOT.json").write_bytes(common.canonical(seal) + b"\n")
            with self.assertRaisesRegex(ValueError, "SNAPSHOT_DIFFERS_FROM_RELEASE"):
                snapshot.verify_snapshot(root, "MERO", release_path=release, release_sha256=pin)

    def test_file_escape_and_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "secret").write_text("fixture")
            (root / "linked").symlink_to(root / "secret")
            for path in ("../secret", "/etc/passwd", "linked"):
                with self.assertRaises(ValueError):
                    common.member(root, path)


class TrainingTests(unittest.TestCase):
    def test_no_retry_and_repeated_seed_requires_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            exploration.reserve_fit(temp, "MERO", "L1", 0, "a" * 64, "b" * 64)
            with self.assertRaisesRegex(ValueError, "NO_RETRY"):
                exploration.reserve_fit(temp, "MERO", "L1", 0, "a" * 64, "b" * 64)
            with self.assertRaisesRegex(ValueError, "SELECTED_RECIPE"):
                exploration.reserve_fit(temp, "MERO", "L2", 1, "a" * 64, "b" * 64)

    def test_failed_forward_is_counted_as_started_only(self):
        count = exploration.ExecutionCounts()
        with self.assertRaises(RuntimeError):
            count.call("train", lambda _: (_ for _ in ()).throw(RuntimeError("fixture")), None)
        self.assertEqual(count.report()["attempted_forwards"]["train"], 1)
        self.assertEqual(count.report()["completed_forwards"]["train"], 0)

    def test_augmentation_is_reproducible_without_changing_duration(self):
        raw = (np.sin(np.arange(8000) / 10) * 3000).astype("<i2").tobytes()
        a = exploration.augment_pcm(raw, np.random.default_rng(42), np)
        b = exploration.augment_pcm(raw, np.random.default_rng(42), np)
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(raw))
        self.assertNotEqual(a, raw)

    def test_real_gradient_and_c11_export_on_algorithm_fixture(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU torch required for actual mathematical parity")
        torch.set_num_threads(1)
        torch.manual_seed(418)
        model = exploration.model_code.build_model(torch)
        bank = exploration.model_code.make_mel_bank(np)
        pcm = (np.sin(np.arange(8000) / 17) * 4000).astype("<i2").tobytes()
        features = exploration.model_code.extract_features(pcm, bank, torch, np)
        mean, scale = np.zeros(40, np.float32), np.ones(40, np.float32)
        before = model.input.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.00012)
        value = model(torch.from_numpy(features).unsqueeze(0))
        loss = exploration.loss_for(value, True, torch, torch.nn.functional)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, model.input.weight))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "input.pcm").write_bytes(pcm)
            rows = [{"row_id": "algorithm-fixture", "pcm_path": "input.pcm", "pcm_sha256": common.digest(pcm)}]
            model.eval()
            pack, report = exploration.export_parity(model, model.state_dict(), bank, mean, scale,
                        rows, root, root, 2, exploration.ExecutionCounts(), torch, np)
            self.assertEqual(len(pack), 216960)
            self.assertTrue(report["passed"])
            self.assertGreater(report["compared_frames"], 0)
            # Check the actual producer report against the independently versioned G5 consumer.
            import v7_device_binding_scored as scored_binding
            manifest = {"schema": scored_binding.MODEL_SCHEMA, "candidate": "MERO", "candidate_id": "hey-mero-v7",
                        "keyword_id": 2, "pack_bytes": len(pack), "pack_sha256": common.digest(pack),
                        "export_parity_passed": True, "export_parity": report, "promotion_allowed": False,
                        "synthetic_research_only": True,
                        **{key: common.digest(("explicit algorithm fixture " + key).encode())
                           for key in scored_binding.PROVENANCE_FIELDS}}
            manifest["export_parity_sha256"] = common.digest((root / "EXPORT_PARITY.json").read_bytes())
            self.assertEqual(scored_binding.validate_manifest(manifest), "MERO")


if __name__ == "__main__":
    unittest.main()
