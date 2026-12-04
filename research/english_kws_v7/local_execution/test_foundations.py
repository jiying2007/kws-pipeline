"""No-model contract attacks and a real namespace fixture with new decoy files.

Synthetic service-shaped objects below are explicitly unit-test metadata. They
do not demonstrate provider success. Real CAS capability evidence is collected
separately from the actual external service, never simulated in this suite.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from research.english_kws_v7.local_execution import claims, identity as I, ledger as L, sandbox


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def fixture_plan():
    """Metadata only: conspicuous fixture IDs, no real release/authority."""
    sid = "fixture-local-execution-contract-test"
    genesis = claims.genesis(sid, h("immutable fixture study"), "fixture-only")
    creation = {"results": [{"local_path": "/FIXTURE/genesis.json", "purpose": "create_library_file",
        "status": "succeeded", "file_id": "file_FIXTURE_ONLY_NOT_PROVIDER_EVIDENCE",
        "library_file_id": "libfile_FIXTURE_ONLY_NOT_PROVIDER_EVIDENCE", "file_name": "FIXTURE.json",
        "local_metadata_applied": True, "path": "/FIXTURE.json", "current_version_number": 0}]}
    creation_raw = I.canonical(creation) + b"\n"
    plan = {"schema": "kws-v7-local-execution-plan-v1", "kind": I.KIND, "purpose": "fixture-only",
        "study_id": sid, "study_spec_sha256": h("immutable fixture study"), "enabled": True,
        "status": "REGISTERED_METADATA_ONLY_NO_EXECUTION_ENTRY", "training_authority": False,
        "registration": {"ref": "1" * 40 + ":research/FIXTURE_ONLY.json", "sha256": h("fixture registration")},
        "pipeline": {"commit": "2" * 40, "code_pins": {p: h("fixture code " + p) for p in I.CODE_FILES}},
        "runtime": {"python_sha256": h("fixture runtime"), "inventory_sha256": h("fixture inventory"), "export_trace_cap": 1},
        "registry": {"provider": I.PROVIDER, "library_file_id": creation["results"][0]["library_file_id"],
                     "genesis_sha256": I.sha(genesis), "creation_response_sha256": I.sha(creation_raw)},
        "release": {"source_execution_sha256": h("fixture source"), "source_registration_sha256": h("fixture source registration"),
            "packet_files_sha256": h("fixture packet"), "confirmation_sha256": h("fixture admission"),
            "snapshots": {c: {"snapshot_sha256": h(c + " snapshot"), "archive_sha256": h(c + " archive"),
                "archive_bytes": 100, "inventory_sha256": h(c + " inventory"), "custody_sha256": h(c + " custody")}
                for c in I.CANDIDATES}}, "budget": copy.deepcopy(I.BUDGET), "policy": copy.deepcopy(I.POLICY)}
    return plan, I.canonical(plan) + b"\n", genesis, creation_raw


def fixture_readback(raw, version):
    return I.canonical({"status": "succeeded", "selected_library_file_id": "libfile_FIXTURE_ONLY_NOT_PROVIDER_EVIDENCE",
        "library_file_id": "libfile_FIXTURE_ONLY_NOT_PROVIDER_EVIDENCE", "file_id": "file_FIXTURE_ONLY_NOT_PROVIDER_EVIDENCE",
        "current_version_number": version, "workspace_path": "/FIXTURE/actual-readback.json", "size_bytes": len(raw),
        "local_metadata_applied": True, "preview": {"encoding": "utf-8", "byte_limit": 8192,
            "truncated": False, "complete": True, "text": raw.decode()}}) + b"\n"


class MetadataContracts(unittest.TestCase):
    def test_default_disabled_and_no_training_entry_even_with_valid_metadata(self):
        path = ROOT / "configs/research/english-kws-v7-local-execution-plan.json"
        raw = path.read_bytes(); plan = I.validate_plan(I.parse(raw))
        self.assertFalse(plan["enabled"])
        I.validate_binding(I.parse((ROOT / "configs/research/english-kws-v7-local-training-binding.json").read_bytes()), raw)
        for value in (plan, fixture_plan()[0]):
            with self.assertRaisesRegex(ValueError, "NO_TRAINING_OR_SOURCE_EXECUTION_ENTRY"):
                I.require_training_entry(value)

    def test_strict_types_paths_and_original_budget(self):
        for mutation in (
            lambda p: p["budget"].__setitem__("optimizer_updates", 192.0),
            lambda p: p["runtime"].__setitem__("export_trace_cap", True),
            lambda p: p["release"]["snapshots"]["VOSEN"].__setitem__("archive_bytes", True),
            lambda p: p["registration"].__setitem__("ref", "1" * 40 + ":research/../escape"),
            lambda p: p.__setitem__("training_authority", True),
        ):
            plan = fixture_plan()[0]; mutation(plan)
            with self.assertRaises(ValueError): I.validate_plan(plan)
        for raw in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError): I.parse(raw)

    def test_binding_and_identity_cannot_mix_candidate_purpose_or_github(self):
        plan, raw, _, _ = fixture_plan()
        binding = {"schema": "kws-v7-local-training-binding-v1", "kind": I.KIND, "purpose": "fixture-only",
            "enabled": True, "training_plan_file_sha256": I.sha(raw), "training_plan_canonical_sha256": I.sha(I.canonical(plan)),
            "registry": plan["registry"], "snapshots": copy.deepcopy(plan["release"]["snapshots"]),
            "private_retention_receipt_sha256": h("fixture retention")}
        I.validate_binding(binding, raw)
        binding["snapshots"]["VOSEN"]["archive_bytes"] = True
        with self.assertRaises(ValueError): I.validate_binding(binding, raw)
        value = {"schema": "kws-v7-local-execution-identity-v1", "kind": I.KIND, "purpose": "fixture-only",
            "study_id": plan["study_id"], "candidate": "VOSEN", "execution_id": "a" * 32, "attempt": 1,
            "plan_canonical_sha256": I.sha(I.canonical(plan)), "registry_file_id": plan["registry"]["library_file_id"],
            "claim_receipt_sha256": h("fixture claim"), "started_sha256": h("fixture started")}
        I.validate_identity(value, plan, "VOSEN")
        value["run_id"] = 123
        with self.assertRaisesRegex(ValueError, "NO_GITHUB_FIELDS"): I.validate_identity(value, plan, "VOSEN")

    def test_directory_independent_request_and_fixed_genesis(self):
        _, raw, genesis, creation = fixture_plan()
        a, ar = claims.prepare_claim(raw, genesis, creation, "VOSEN", "a" * 32)
        b, br = claims.prepare_claim(raw, genesis, creation, "VOSEN", "b" * 32)
        self.assertEqual(a["library_file_id"], b["library_file_id"])
        self.assertEqual(a["expected_current_version"], 0)
        self.assertEqual(I.parse(ar)["slots"]["VOSEN"]["claim_key"], I.parse(br)["slots"]["VOSEN"]["claim_key"])
        with self.assertRaisesRegex(ValueError, "EXACT_PREREGISTERED_GENESIS"):
            claims.prepare_claim(raw, genesis + b" ", creation, "VOSEN", "a" * 32)

    def test_fake_empty_before_at_current_version_cannot_overwrite_claim(self):
        _, raw, genesis, creation = fixture_plan()
        _, claimed = claims.prepare_claim(raw, genesis, creation, "VOSEN", "a" * 32)
        readback = fixture_readback(claimed, 1)
        with self.assertRaisesRegex(ValueError, "BEFORE_BYTES_MATCH_ACTUAL_SERVICE_READ"):
            claims.prepare_claim(raw, genesis, readback, "VOSEN", "b" * 32, trusted_readback_sha256=I.sha(readback))
        with self.assertRaisesRegex(ValueError, "ALREADY_CLAIMED"):
            claims.prepare_claim(raw, claimed, readback, "VOSEN", "b" * 32, trusted_readback_sha256=I.sha(readback))
        with self.assertRaisesRegex(ValueError, "TRUSTED_EXTERNAL_RESPONSE_PIN"):
            claims.prepare_claim(raw, claimed, readback, "MERO", "b" * 32)
        with self.assertRaises(ValueError):
            claims.prepare_claim(raw, claimed, fixture_readback(claimed, True), "MERO", "b" * 32,
                                 trusted_readback_sha256=I.sha(fixture_readback(claimed, True)))

    def test_claim_preserves_other_slot_and_terminal_never_releases(self):
        _, raw, genesis, creation = fixture_plan()
        _, ar = claims.prepare_claim(raw, genesis, creation, "VOSEN", "a" * 32)
        rb = fixture_readback(ar, 1)
        req, both = claims.prepare_claim(raw, ar, rb, "MERO", "b" * 32, trusted_readback_sha256=I.sha(rb))
        self.assertEqual(I.parse(both)["slots"]["VOSEN"], I.parse(ar)["slots"]["VOSEN"])
        claims.validate_transition(req, ar, both)
        terminal, stopped = claims.prepare_terminal(raw, ar, rb, "VOSEN", "a" * 32, "UNKNOWN", h("fixture stop"), trusted_readback_sha256=I.sha(rb))
        claims.validate_transition(terminal, ar, stopped)
        rb2 = fixture_readback(stopped, 2)
        with self.assertRaisesRegex(ValueError, "ALREADY_CLAIMED"):
            claims.prepare_claim(raw, stopped, rb2, "VOSEN", "c" * 32, trusted_readback_sha256=I.sha(rb2))

    def test_conflict_or_uncertain_readback_never_closes_a_claim(self):
        _, raw, genesis, creation = fixture_plan()
        request, after = claims.prepare_claim(raw, genesis, creation, "VOSEN", "a" * 32)
        conflict = I.canonical({"results": [{"status": "failed", "error_code": "conflict"}]})
        rb = fixture_readback(after, 1)
        with self.assertRaisesRegex(ValueError, "PROVIDER_DID_NOT_ACCEPT"):
            claims.accept_provider_closure(raw, request, genesis, creation, after, conflict, rb, after,
                expected_provider_response_sha256=I.sha(conflict), expected_readback_response_sha256=I.sha(rb))
        partial = I.parse(rb); partial["preview"]["complete"] = False; bad = I.canonical(partial)
        with self.assertRaisesRegex(ValueError, "NO_PARTIAL_OR_UNCERTAIN"):
            claims.prepare_claim(raw, after, bad, "MERO", "b" * 32, trusted_readback_sha256=I.sha(bad))


class LedgerContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.environ.get("KWS_LOCAL_LEDGER_FIXTURE_ROOT") or tempfile.mkdtemp(prefix="kws-v7-ledger-fixtures-"))
        cls.root.mkdir(parents=True, exist_ok=True)
        cls.train = [h("TRAIN FIXTURE " + str(i)) for i in range(36)]
        cls.dev = [h("DEV FIXTURE " + str(i)) for i in range(12)]
        cls.logits = struct.pack("<140f", *([0.1, 0.2, 0.3, 0.4] * 35))
        cls.contract = L.logits_contract(h("FIXTURE FEATURES"), 35)

    def new(self, suffix=""):
        path = self.root / (self._testMethodName + suffix)
        return L.FirstReturnLedger.create(path, purpose="fixture-only", study_id="fixture-local-ledger-test",
            candidate="VOSEN", execution_id_value="c" * 32, plan_file_sha256=h("FIXTURE PLAN"),
            claim_receipt_sha256=h("FIXTURE CLAIM NOT AUTHORITY"), expected_training_rows=self.train,
            expected_development_rows=self.dev)

    def forward(self, journal, kind="train_forward", row=None):
        journal.entered(kind, request_sha256=h("FIXTURE REQUEST"), return_contract=self.contract,
                        row_sha256=self.train[0] if kind == "train_forward" else row)
        journal.returned(self.logits)

    def test_complete_fixed_budget_and_full_dev_then_no_reuse(self):
        journal = self.new()
        for _ in range(192):
            self.forward(journal); self.forward(journal)
            journal.entered("update", request_sha256=h("FIXTURE UPDATE"), return_contract=L.UPDATE_CONTRACT)
            journal.returned(b"null\n", post_update_state_digests={k: h("FIXTURE " + k) for k in ("model_sha256", "optimizer_sha256", "rng_sha256")})
        with self.assertRaises(ValueError): self.forward(journal)
        journal.freeze(model_sha256=h("FIXTURE FROZEN MODEL"), normalization_sha256=h("FIXTURE TRAIN NORMALIZATION"))
        for _ in range(2): self.forward(journal, "frozen_reload_forward")
        self.forward(journal, "onnx_trace_forward")
        with self.assertRaises(ValueError): journal.complete()
        for row in self.dev: self.forward(journal, "development_forward", row)
        with self.assertRaises(ValueError): self.forward(journal, "development_forward", self.dev[0])
        journal.complete()
        result = L.inspect_ledger(journal.root)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["counts"]["entered"], {"train_forward":384,"update":192,"frozen_reload_forward":2,"onnx_trace_forward":1,"development_forward":12})
        with self.assertRaises(ValueError): self.forward(journal)
        with self.assertRaises(FileExistsError): self.new()

    def test_entry_precedes_return_and_unknown_is_not_resumable(self):
        journal = self.new()
        journal.entered("train_forward", request_sha256=h("FIXTURE"), return_contract=self.contract, row_sha256=self.train[0])
        self.assertEqual(L.inspect_ledger(journal.root)["status"], "UNKNOWN")
        with self.assertRaisesRegex(ValueError, "PENDING_CALL"): self.forward(journal)
        journal.stop("FIXTURE_WORKER_DIED")
        self.assertEqual(L.inspect_ledger(journal.root)["status"], "UNKNOWN")
        with self.assertRaises(ValueError): journal.returned(self.logits)

    def test_original_bad_return_kept_before_rejection(self):
        journal = self.new()
        journal.entered("train_forward", request_sha256=h("FIXTURE"), return_contract=self.contract, row_sha256=self.train[0])
        raw = struct.pack("<f", float("nan")) + self.logits[4:]
        with self.assertRaisesRegex(ValueError, "NONFINITE"): journal.returned(raw)
        self.assertEqual((journal.root / "return-000001.bin").read_bytes(), raw)
        result = L.inspect_ledger(journal.root)
        self.assertEqual(result["status"], "STOPPED")
        self.assertEqual(result["counts"]["returned"]["train_forward"], 1)
        self.assertEqual(result["counts"]["qualified"]["train_forward"], 0)

    def test_return_cannot_supply_a_new_shape_or_scalar_as_logits(self):
        journal = self.new()
        journal.entered("train_forward", request_sha256=h("FIXTURE"), return_contract=self.contract, row_sha256=self.train[0])
        with self.assertRaisesRegex(ValueError, "PREDECLARED_COMPLETE_LOGITS"): journal.returned(struct.pack("<f", 1.0))
        result = L.inspect_ledger(journal.root)
        self.assertEqual(result["counts"]["returned"]["train_forward"], 1)
        self.assertEqual(result["counts"]["qualified"]["train_forward"], 0)

    def test_dev_before_freeze_wrong_train_row_and_scalar_contract_rejected(self):
        journal = self.new()
        with self.assertRaisesRegex(ValueError, "FROZEN_BEFORE"): self.forward(journal, "development_forward", self.dev[0])
        with self.assertRaises(ValueError):
            journal.entered("train_forward", request_sha256=h("FIXTURE"), return_contract=self.contract, row_sha256=self.dev[0])
        contract = copy.deepcopy(self.contract); contract["shape"] = [1]
        with self.assertRaisesRegex(ValueError, "EXPECTED_BATCH_ONE_TIME_FOUR"):
            journal.entered("train_forward", request_sha256=h("FIXTURE"), return_contract=contract, row_sha256=self.train[0])

    def test_optimizer_none_and_separate_state_evidence(self):
        journal = self.new(); self.forward(journal); self.forward(journal)
        journal.entered("update", request_sha256=h("FIXTURE"), return_contract=L.UPDATE_CONTRACT)
        with self.assertRaisesRegex(ValueError, "MUST_BE_NONE"):
            journal.returned(struct.pack("<f", 1.0), post_update_state_digests={k:h(k) for k in ("model_sha256","optimizer_sha256","rng_sha256")})
        result = L.inspect_ledger(journal.root)
        self.assertEqual(result["counts"]["entered"]["update"], 1)
        self.assertEqual(result["counts"]["qualified"]["update"], 0)

    def test_zero_call_forged_completion_rejected_even_with_matching_hashes(self):
        journal = self.new()
        fake = {"schema":"kws-v7-local-ledger-terminal-v1","status":"COMPLETED","reason":None,"error_type":None,
            "counts":journal.state.summary(),"pending":None,"last_event_sha256":journal.previous_sha256,
            "resume_allowed":False,"release_claim_allowed":False,"training_authority":False}
        L.write_new(journal.root / "COMPLETED.json", I.canonical(fake))
        with self.assertRaisesRegex(ValueError, "ALL_FIXED_TRAIN_AUX"): L.inspect_ledger(journal.root)

    def test_valid_hash_chain_does_not_allow_wrong_kind_or_ordinal(self):
        for key, value in (("kind", "development_forward"), ("ordinal", 2), ("ordinal", True)):
            journal = self.new("-" + key + "-" + str(value)); self.forward(journal)
            path = journal.root / "000002.returned.json"
            event = I.parse(path.read_bytes()); event["payload"][key] = value
            path.write_bytes(I.canonical(event) + b"\n")
            # Event 2's predecessor is unchanged; replay must reject its own
            # semantic binding before reaching any following changed hash.
            with self.assertRaisesRegex(ValueError, "RETURN_KIND_AND_ORDINAL"): L.inspect_ledger(journal.root)

    def test_qualified_tensor_is_rechecked_not_just_its_pin(self):
        journal = self.new(); self.forward(journal)
        raw = struct.pack("<f", float("nan")) + self.logits[4:]
        (journal.root / "return-000001.bin").write_bytes(raw)
        returned_path = journal.root / "000002.returned.json"
        returned = I.parse(returned_path.read_bytes()); returned["payload"]["original_return"]["sha256"] = I.sha(raw)
        returned_raw = I.canonical(returned) + b"\n"; returned_path.write_bytes(returned_raw)
        qualified_path = journal.root / "000003.qualified.json"
        qualified = I.parse(qualified_path.read_bytes()); qualified["previous_sha256"] = I.sha(returned_raw)
        qualified["payload"]["returned_sha256"] = I.sha(returned_raw)
        qualified_path.write_bytes(I.canonical(qualified) + b"\n")
        with self.assertRaisesRegex(ValueError, "NONFINITE_ORIGINAL_RETURN"): L.inspect_ledger(journal.root)

    def test_duplicate_or_wrong_entered_reference_rejected(self):
        journal = self.new("-duplicate"); self.forward(journal)
        returned = I.parse((journal.root / "000002.returned.json").read_bytes())
        returned["sequence"] = 3
        returned["previous_sha256"] = I.sha((journal.root / "000002.returned.json").read_bytes())
        (journal.root / "000003.qualified.json").unlink()
        (journal.root / "000003.returned.json").write_bytes(I.canonical(returned) + b"\n")
        with self.assertRaisesRegex(ValueError, "ONE_RETURN_FOR_EXACT_ENTERED"): L.inspect_ledger(journal.root)
        other = self.new("-reference"); self.forward(other)
        path = other.root / "000002.returned.json"
        value = I.parse(path.read_bytes()); value["payload"]["entered_sha256"] = h("WRONG FIXTURE ENTERED EVENT")
        path.write_bytes(I.canonical(value) + b"\n")
        with self.assertRaisesRegex(ValueError, "ONE_RETURN_FOR_EXACT_ENTERED"): L.inspect_ledger(other.root)

    def test_abrupt_process_exit_preserves_entered_unknown(self):
        path = self.root / self._testMethodName
        code = """import os,sys
sys.path.insert(0,sys.argv[1])
from research.english_kws_v7.local_execution import ledger as L
from hashlib import sha256
h=lambda s:sha256(s.encode()).hexdigest()
train=[h('T'+str(i)) for i in range(36)]
dev=[h('D'+str(i)) for i in range(12)]
j=L.FirstReturnLedger.create(sys.argv[2],purpose='fixture-only',study_id='fixture-abrupt-process-exit',candidate='VOSEN',execution_id_value='d'*32,plan_file_sha256=h('FIXTURE PLAN'),claim_receipt_sha256=h('FIXTURE CLAIM'),expected_training_rows=train,expected_development_rows=dev)
j.entered('train_forward',request_sha256=h('FIXTURE REQUEST'),return_contract=L.logits_contract(h('FIXTURE FEATURES'),35),row_sha256=train[0])
os._exit(23)
"""
        result = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(ROOT), str(path)], capture_output=True)
        self.assertEqual(result.returncode, 23)
        receipt = L.inspect_ledger(path)
        self.assertEqual(receipt["status"], "UNKNOWN")
        self.assertEqual(receipt["counts"]["entered"]["train_forward"], 1)
        self.assertEqual(receipt["counts"]["returned"]["train_forward"], 0)
        (self.root / (self._testMethodName + "-process-result.json")).write_bytes(I.canonical({
            "exit_code": result.returncode, "stdout_sha256": I.sha(result.stdout),
            "stderr_sha256": I.sha(result.stderr), "source_model_training_calls": 0}) + b"\n")

    def test_no_model_runtime_imported(self):
        self.assertFalse(set(sys.modules) & {"torch", "onnx", "onnxruntime", "transformers", "numpy"})


class NamespaceCapability(unittest.TestCase):
    def test_actual_decoy_only_isolation(self):
        parent = Path(os.environ.get("KWS_LOCAL_NAMESPACE_FIXTURE_ROOT") or tempfile.mkdtemp(prefix="kws-v7-namespace-fixture-"))
        parent.mkdir(parents=True, exist_ok=True)
        receipt = sandbox.run_file_fixture(parent / "actual")
        self.assertEqual(receipt["status"], "PASS_ACTUAL_FILE_AND_NETWORK_ISOLATION",
                         "Actual failure preserved at " + str(parent / "actual"))
        self.assertEqual(receipt["source_model_training_calls"], 0)


if __name__ == "__main__":
    unittest.main()
