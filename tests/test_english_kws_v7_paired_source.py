"""Constructed request controls, with no source model or audio calls."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

PATH = Path(__file__).resolve().parents[1] / "research/english_kws_v7/paired_source/paired_source.py"
SPEC = importlib.util.spec_from_file_location("kws_paired_source", PATH)
M = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = M
SPEC.loader.exec_module(M)


class PairedSourceTests(unittest.TestCase):
    def setUp(self):
        self.policy = M.EnginePolicy("test-native", "1" * 64,
                                     ("_", "h", "v", "b", "s", "z", "n", " ", "."),
                                     (7, 8), "")

    def block(self, *, role="development", parent="speaker-a", block="block-a", seed=101):
        return M.build_block(self.policy, role=role, parent_id=parent,
                             intervention_block=block, native_sid=2, native_seed=seed,
                             token_programs={block + "-left": (1, 2, 4, 6),
                                             block + "-right": (1, 3, 4, 6)},
                             parameters={"native_sampling_parameters": {"length_scale": 1.0},
                                         "added_bos_eos": False})

    def verify(self, rows):
        return M.verify_minimal_pair(*rows, self.policy, changed_index=1, left_token=2, right_token=3)

    def test_matched_actual_pair_and_separate_row_ids(self):
        rows = self.block()
        self.assertNotEqual(rows[0]["row_id"], rows[1]["row_id"])
        self.assertEqual(rows[0]["actual_native_request"]["native_seed"],
                         rows[1]["actual_native_request"]["native_seed"])
        receipt = self.verify(rows)
        self.assertTrue(receipt["request_control_verified"])
        self.assertFalse(receipt["pronunciation_verified"])
        self.assertFalse(receipt["acoustic_causality_verified"])
        self.assertFalse(receipt["training_authority"])

    def test_uniform_suffix_has_no_label_input_and_preserves_parameters(self):
        parameters = {"sampling": {"nested": [0.667, 1.0, 0.8]}, "added_blank": False}
        original = copy.deepcopy(parameters)
        rows = M.build_block(self.policy, role="development", parent_id="speaker-a",
                             intervention_block="block-a", native_sid=0, native_seed=9,
                             token_programs={"name-like": (1, 2, 4, 6), "open-control": (1, 6, 4)},
                             parameters=parameters)
        self.assertEqual(parameters, original)
        for row in rows:
            request = row["actual_native_request"]
            self.assertEqual(request["input_ids"][-2:], [7, 8])
            self.assertEqual(request["explicit_ipa"], "".join(request["tokens"]))
            self.assertEqual(request["sampling"], parameters["sampling"])
        rows[0]["actual_native_request"]["sampling"]["nested"][0] = 0
        self.assertEqual(parameters, original)
        self.assertEqual(rows[1]["actual_native_request"]["sampling"], original["sampling"])

    def test_seed_and_other_parameter_confound_are_rejected(self):
        mutations = [("native_seed", 102), ("native_sid", 3), ("new_runtime_option", 1),
                     ("native_sampling_parameters", {"length_scale": 2.0}),
                     ("added_bos_eos", True), ("program_name", "different")]
        for key, value in mutations:
            with self.subTest(key=key):
                rows = self.block(); rows[1]["actual_native_request"][key] = value
                with self.assertRaises(ValueError):
                    self.verify(rows)

    def test_engine_checkpoint_vocabulary_and_policy_pins_are_checked(self):
        for key in ("engine", "checkpoint_sha256", "vocabulary_sha256", "suffix_policy_sha256"):
            with self.subTest(key=key):
                rows = self.block(); rows[1]["actual_native_request"][key] = "changed"
                with self.assertRaises(ValueError):
                    self.verify(rows)

    def test_token_rendering_cannot_hide_extra_mutation(self):
        for key, value in (("tokens", ["h", "b", "s", "n"]), ("explicit_ipa", "invented")):
            rows = self.block(); rows[1]["actual_native_request"][key] = value
            with self.assertRaises(ValueError):
                self.verify(rows)

    def test_equal_length_is_not_a_single_substitution(self):
        rows = self.block()
        request = rows[1]["actual_native_request"]
        request["input_ids"][2] = 5
        request["tokens"][2] = "z"
        request["explicit_ipa"] = "".join(request["tokens"])
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_missing_or_class_specific_extra_suffix_is_rejected(self):
        for suffix in ([], [7, 8, 7, 8]):
            rows = self.block(); request = rows[1]["actual_native_request"]
            request["input_ids"] = request["input_ids"][:-2] + suffix
            request["tokens"] = [self.policy.vocabulary[i] for i in request["input_ids"]]
            request["explicit_ipa"] = "".join(request["tokens"])
            with self.assertRaises(ValueError):
                self.verify(rows)

    def test_suffix_cannot_be_intervention_position_or_reapplied(self):
        with self.assertRaises(ValueError):
            M.verify_minimal_pair(*self.block(), self.policy, changed_index=4, left_token=7, right_token=8)
        with self.assertRaises(ValueError):
            M.build_block(self.policy, role="dev", parent_id="a", intervention_block="b",
                          native_sid=0, native_seed=2, token_programs={"a": (1, 7, 8), "b": (2, 7, 8)},
                          parameters={})

    def test_wrong_declaration_and_invalid_integers(self):
        for index, left, right in ((True, 2, 3), (0, 2, 3), (1, True, 3),
                                   (1, 2, 2), (1, -1, 3), (1, 2, 40)):
            with self.subTest(index=index, left=left, right=right):
                with self.assertRaises(ValueError):
                    M.verify_minimal_pair(*self.block(), self.policy, changed_index=index,
                                          left_token=left, right_token=right)

    def test_design_allows_shared_seeds_only_inside_a_block(self):
        rows = self.block() + self.block(block="block-b", seed=102)
        receipt = M.verify_design(rows, {self.policy.engine: self.policy})
        self.assertEqual((receipt["rows"], receipt["blocks"], receipt["native_seeds"]), (4, 2, 2))
        self.assertFalse(receipt["all_pairs_verified"])
        rows[2]["actual_native_request"]["native_seed"] = 101
        rows[3]["actual_native_request"]["native_seed"] = 101
        with self.assertRaisesRegex(ValueError, "crosses intervention blocks"):
            M.verify_design(rows, {self.policy.engine: self.policy})

    def test_parent_and_seed_isolation_between_roles(self):
        policies = {self.policy.engine: self.policy}
        valid = self.block() + self.block(role="calibration", parent="speaker-b", block="block-b", seed=102)
        for row in valid[2:]:
            row["actual_native_request"]["native_sid"] = 3
        self.assertTrue(M.verify_design(valid, policies)["request_partition_verified"])
        bad_parent = self.block() + self.block(role="calibration", block="block-b", seed=102)
        with self.assertRaisesRegex(ValueError, "parent crosses roles"):
            M.verify_design(bad_parent, policies)
        with self.assertRaisesRegex(ValueError, "reserved identity"):
            M.verify_design(valid, policies, reserved_parents=("speaker-b",))
        with self.assertRaisesRegex(ValueError, "reserved identity"):
            M.verify_design(valid, policies, reserved_seeds=(102,))

    def test_native_sid_aliases_and_parent_remapping_cannot_cross_roles_or_blocks(self):
        policies = {self.policy.engine: self.policy}
        alias = self.block() + self.block(role="calibration", parent="speaker-alias",
                                         block="block-b", seed=102)
        with self.assertRaisesRegex(ValueError, "conflicting canonical parent"):
            M.verify_design(alias, policies)
        remapped = self.block() + self.block(block="block-b", seed=102)
        for row in remapped[2:]:
            row["actual_native_request"]["native_sid"] = 3
        with self.assertRaisesRegex(ValueError, "changes native SID"):
            M.verify_design(remapped, policies)

    def test_direct_actual_requests_cannot_repeat_the_suffix_on_both_sides(self):
        rows = self.block()
        for row in rows:
            request = row["actual_native_request"]
            request["input_ids"] += list(self.policy.suffix_ids)
            request["tokens"] = [self.policy.vocabulary[token] for token in request["input_ids"]]
            request["explicit_ipa"] = "".join(request["tokens"])
        with self.assertRaisesRegex(ValueError, "more than once"):
            self.verify(rows)
        with self.assertRaisesRegex(ValueError, "more than once"):
            M.verify_design(rows, {self.policy.engine: self.policy})

    def test_duplicate_rows_incomplete_blocks_and_changed_block_identity(self):
        policies = {self.policy.engine: self.policy}
        for rows in ([self.block()[0]], self.block() + [self.block()[0]]):
            with self.assertRaises(ValueError):
                M.verify_design(rows, policies)
        rows = self.block(); rows[1]["parent_id"] = "different"
        with self.assertRaises(ValueError):
            M.verify_design(rows, policies)

    def test_unexpected_parameters_cannot_be_silently_coerced(self):
        rows = self.block(); rows[0]["actual_native_request"]["extra"] = 1
        rows[1]["actual_native_request"]["extra"] = 1.0
        with self.assertRaises(ValueError):
            self.verify(rows)
        rows[1]["actual_native_request"]["extra"] = float("nan")
        with self.assertRaises(ValueError):
            self.verify(rows)

    def test_token_only_engine_with_empty_suffix(self):
        policy = M.EnginePolicy("tokens-only", "2" * 64, ("A", "B"))
        rows = M.build_block(policy, role="dev", parent_id="a", intervention_block="b",
                             native_sid=0, native_seed=1, token_programs={"a": (0,), "b": (1,)},
                             parameters={})
        self.assertNotIn("explicit_ipa", rows[0]["actual_native_request"])
        self.assertTrue(M.verify_minimal_pair(*rows, policy, changed_index=0,
                                             left_token=0, right_token=1)["request_control_verified"])


if __name__ == "__main__":
    unittest.main()
