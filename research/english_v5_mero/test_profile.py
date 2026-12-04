"""V5 single English word; standard-library checks, no inference or network."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import re
import unittest
import subprocess
import tempfile
import shutil
import importlib.util

ROOT=Path(__file__).resolve().parents[2]
PROFILE=ROOT/"configs/research/english-v5-mero-only.json"
HERE=Path(__file__).resolve().parent


class SingleEnglishTarget(unittest.TestCase):
    def test_exclusive_runtime_target_and_ipa(self):
        p=json.loads(PROFILE.read_bytes())
        self.assertEqual(p["schema"],"english-v5-mero-only-pipeline-v1")
        self.assertEqual(p["active_keyword_count"],1)
        self.assertEqual(p["selected_english_target"]["id"],"hey_mero")
        self.assertEqual(p["selected_english_target"]["text"],"Hey Mero")
        self.assertEqual(p["selected_english_target"]["ipa"],"/heɪ ˈmɛroʊ/")
        self.assertEqual(p["selected_english_target"]["keyword_event_id"],1)
        self.assertEqual(p["ctc"],{
            "0":"<blank>","1":"HEY","2":"MEH","3":"ROH"})
        self.assertEqual(p["target_ctc_sequence"],[1,2,3])
        self.assertEqual(p["restrictions"]["new_english_positive_keywords"],
                         ["hey_mero"])
        self.assertTrue(p["historical"]["never_remap_other_word_to_background"])

    def test_target_state_and_gates_are_not_fake_claims(self):
        p=json.loads(PROFILE.read_bytes())
        self.assertIsNone(p["data_source"]["new_weights_sha256"])
        self.assertIsNone(p["data_source"]["training_run_id"])
        self.assertEqual(p["architecture"]["primary"],"causal_fsmn_ctc")
        self.assertEqual(p["architecture"]["ctc_classes"],4)
        self.assertEqual(p["architecture"]["left_memory"],4)
        self.assertEqual(p["architecture"]["features"]["center"],False)
        self.assertEqual(p["quality_targets"]["mero_frr_max"],0.05)
        self.assertEqual(p["quality_targets"]["far_per_hour_max"],0.1)
        self.assertIn("ssc305",p["gates"]["l3"])
        self.assertEqual(p["status"],
             "research_selected_single_target_not_device_qualified")

    def test_public_c_ctc_interface_only_has_one_keyword(self):
        h=(HERE/"mero_ctc.h").read_text()
        c=(HERE/"mero_ctc.c").read_text()
        self.assertIn("#define EN_V5_MERO_TOKEN_COUNT 4u",h)
        self.assertIn("#define EN_V5_MERO_KEYWORD_ID 1u",h)
        self.assertIn("EN_V5_NONFINITE",h)
        self.assertIn("en_v5_mero_reset",c)
        self.assertIn("en_v5_mero_discontinuity",c)
        self.assertIn("available_after_sample",c)
        self.assertNotIn("Vosen",h+c)
        self.assertNotIn("Vozen",h+c)

    def test_frozen_43k_original_weight_pack_contract(self):
        spec=importlib.util.spec_from_file_location(
            "mero43_packer_contract",HERE/"pack_mero43.py")
        model=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        proof=model.source_check()
        self.assertEqual(proof["status"],"SOURCE_ONLY_NO_NEW_MODEL")
        self.assertEqual(proof["model_parameters"],43876)
        self.assertEqual(proof["pack_bytes"],216960)
        self.assertEqual(proof["artifact_id"],14514228406)
        self.assertEqual(proof["optimizer_updates"],0)
        self.assertFalse(proof["calibration_or_locked_pcm_opened"])

    def test_43k_end_to_end_c11_synthetic_streaming_contract(self):
        # Historical V5 CTC is reused; the new code supplies actual FFT512 /
        # logMel40 and four-block trained-model geometry without any C heap.
        sources=[HERE/"mero43_stream.c",HERE/"mero_ctc.c",
                 HERE/"test_mero43_stream.c"]
        with tempfile.TemporaryDirectory(prefix="mero-v5-43k-") as td:
            for compiler in ("gcc","clang"):
                self.assertIsNotNone(shutil.which(compiler))
                executable=Path(td)/("mero43-"+compiler)
                command=[compiler,"-std=c11","-Wall","-Wextra","-Werror",
                    "-pedantic","-O2","-ffp-contract=off",
                    "-I",str(HERE),*(str(p) for p in sources),
                    "-lm","-o",str(executable)]
                subprocess.run(command,check=True,capture_output=True,
                               text=True,timeout=45)
                tested=subprocess.run([str(executable)],check=True,
                               capture_output=True,text=True,timeout=30)
                self.assertIn(
                    "ENGLISH_V5_MERO43_PCM_MEL_FSMN_CTC_STREAM_CONTRACT_PASS",
                    tested.stdout)


    def test_standalone_43k_sdk_build_install_and_consumption(self):
        """Real host GCC/Clang installed target, not a mock or SSC305 board."""
        import os
        import sys
        if sys.flags.optimize:
            self.skipTest("single actual GCC/Clang package build in normal mode")
        self.assertIsNotNone(shutil.which("cmake"))
        self.assertIsNotNone(shutil.which("ctest"))
        for compiler in ("gcc","clang"):
            with tempfile.TemporaryDirectory(prefix="heym43-install-"+compiler) as temp:
                root=Path(temp)
                build=root/"build"
                prefix=root/"install"
                consumer=root/"consumer"
                consumer.mkdir()
                env=os.environ.copy()
                env["CC"]=compiler
                for command in (
                    ["cmake","-S",str(HERE),"-B",str(build),
                     "-DCMAKE_BUILD_TYPE=Release",
                     "-DHEY_MERO43_BUILD_TESTS=ON",
                     "-DHEY_MERO43_BUILD_HOST_TOOL=ON",
                     "-DHEY_MERO43_BUILD_LIVE_TOOL=ON",
                     "-DCMAKE_INSTALL_PREFIX="+str(prefix)],
                    ["cmake","--build",str(build),"--parallel","2"],
                    ["ctest","--test-dir",str(build),"--output-on-failure"],
                    ["cmake","--install",str(build)]):
                    subprocess.run(command,check=True,env=env,
                                   capture_output=True,text=True,timeout=100)
                # CTest must execute both real tests in Release/-DNDEBUG;
                # merely seeing an executable with exit status 0 is not enough.
                inventory=subprocess.run(
                    ["ctest","--test-dir",str(build),"-N"],
                    check=True,env=env,capture_output=True,text=True,timeout=30)
                self.assertIn("Total Tests: 2",inventory.stdout)
                self.assertTrue((prefix/"lib/libheym43_stream.a").is_file())
                self.assertTrue((prefix/"include/heym43/mero43_stream.h").is_file())
                self.assertTrue((prefix/"include/heym43/mero_ctc.h").is_file())
                self.assertTrue((prefix/"lib/cmake/HeyMero43/HeyMero43Targets.cmake").is_file())
                subprocess.run([sys.executable, "-I", "-B", str(HERE/"test_live_input.py"),
                                str(prefix/"bin/heym43-live")], check=True, timeout=30)
                consumer.joinpath("CMakeLists.txt").write_text(
                    "cmake_minimum_required(VERSION 3.18)\n"
                    "project(mero43_consumer C)\n"
                    "find_package(HeyMero43 0.1 CONFIG REQUIRED)\n"
                    "add_executable(consumer main.c)\n"
                    "target_link_libraries(consumer PRIVATE HeyMero43::stream)\n")
                consumer.joinpath("main.c").write_text(
                    '#include "mero43_stream.h"\n'
                    "int main(void) {return en_v5_m43_model_bytes()==0; }\n")
                for command in (
                    ["cmake","-S",str(consumer),"-B",str(root/"consumer-build"),
                     "-DCMAKE_PREFIX_PATH="+str(prefix)],
                    ["cmake","--build",str(root/"consumer-build"),"--parallel","2"],
                    [str(root/"consumer-build"/"consumer")]):
                    subprocess.run(command,check=True,env=env,
                                   capture_output=True,text=True,timeout=100)

    def test_v6_frozen_model_provenance_and_fresh_qa_not_promotion(self):
        """V6 source-only model identity and independent-quality boundary."""
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        self.assertEqual(q["schema"],"english-v6-mero-frozen-quality-evidence-v1")
        self.assertEqual(q["active_keyword"]["text"],"Hey Mero")
        self.assertEqual(q["active_keyword"]["ipa"],"/heɪ ˈmɛroʊ/")
        self.assertEqual(q["active_keyword"]["count"],1)
        self.assertEqual(set(q["models"]),{"B0","B1"})
        self.assertEqual(q["models"]["B0"]["parameter_count"],43876)
        self.assertEqual(q["models"]["B1"]["parameter_count"],43876)
        self.assertEqual(q["models"]["B0"]["artifact_id"],14514228406)
        self.assertEqual(q["models"]["B1"]["artifact_id"],14539983171)
        self.assertEqual(q["models"]["B1"]["pt_sha256"],"20d0c4632224cf332460493695c0dd21927a80ed13034a9531f5d5230d2f7e05")
        self.assertTrue(q["models"]["B0"]["c11_proven"])
        self.assertFalse(q["models"]["B1"]["c11_proven"])
        self.assertEqual(q["new_prospective_source"]["run_id"],44554345276)
        self.assertEqual(q["new_prospective_source"]["artifact_id"],14543254675)
        self.assertEqual(q["new_prospective_source"]["original_full_pcm16_wav_count"],32)
        self.assertEqual(q["new_prospective_source"]["independent_piper_speaker_indices"],list(range(488,496)))
        self.assertEqual(q["new_prospective_source"]["quality_admission"],"PASS_SYNTHETIC_MACHINE_QA_ONLY")
        self.assertEqual(q["new_prospective_source"]["admitted_positive_count"],6)
        self.assertEqual(q["new_prospective_source"]["admitted_ordinary_count"],8)
        self.assertTrue(q["new_prospective_source"]["nearphone_unknown"])
        self.assertEqual(q["old_development"]["status"],"EXPOSED_NOT_INDEPENDENT")
        self.assertEqual(q["software"]["sdk_pr"],842)
        self.assertEqual(q["software"]["physical_ssc305"],"NOT_RUN")
        self.assertEqual(q["promotion"]["independent_b0_b1_comparison"],
                         "OBSERVED_RESEARCH_DIAGNOSTIC_INCONCLUSIVE")
        paired=q["paired_development_comparison"]
        self.assertEqual(paired["workflow_run_id"],44640947580)
        self.assertEqual(paired["artifact_id"],14585918123)
        self.assertEqual(paired["machine_qualified_original_positive"],6)
        self.assertEqual(paired["machine_qualified_original_ordinary"],8)
        self.assertEqual(paired["unqualified_unknown_excluded"],18)
        self.assertEqual((paired["original"]["B0_positive_hits"],
                          paired["original"]["B1_positive_hits"]),(5,6))
        self.assertEqual((paired["half_gain"]["B0_positive_hits"],
                          paired["half_gain"]["B1_positive_hits"]),(1,1))
        self.assertEqual((paired["snr10"]["B0_positive_hits"],
                          paired["snr10"]["B1_positive_hits"]),(5,5))
        self.assertEqual(sum(paired["original"][k] for k in
                   ("B0_ordinary_false_or_extra","B1_ordinary_false_or_extra")),0)
        self.assertTrue(paired["derived_conditions_are_not_independent_denominators"])
        self.assertFalse(paired["model_selection_allowed"])
        self.assertFalse(paired["product_promotion_allowed"])
        self.assertFalse(q["promotion"]["product_promotion_allowed"])
        self.assertTrue(q["restrictions"]["no_work_codex"])

    def test_v6_saved_original_ctc_forensics_pins_and_no_promotion(self):
        """Saved true 14-clip PCM/logit finding; no model is executed in CI."""
        evidence=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        result=evidence["acoustic_forensics"]
        self.assertEqual(result["status"],"SAVED_EVIDENCE_ONLY_NO_NEW_FORWARDS")
        self.assertEqual(result["paired_run_id"],44640947580)
        self.assertEqual(result["paired_result_artifact_id"],14585918123)
        self.assertEqual(result["positive_original_count"],6)
        self.assertEqual(result["ordinary_original_count"],8)
        self.assertEqual(result["positive_source_groups"],4)
        self.assertEqual(result["total_source_groups_in_comparison"],8)
        self.assertEqual(result["unqualified_excluded_count"],18)
        self.assertEqual(result["initial_25ms_model_frame_argmax_hey"],
                         {"B0":{"positive":6,"ordinary":8},
                          "B1":{"positive":6,"ordinary":8}})
        self.assertEqual(result["half_gain_positive_misses_without_meh"],
                         {"B0":5,"B1":5})
        self.assertLess(result["max_first_25ms_to_whole_rms_ratio"],0.05)
        self.assertFalse(result["half_gain_frame_logits_preserved"])
        self.assertFalse(result["new_model_promotion_allowed"])
        self.assertFalse(evidence["promotion"]["product_promotion_allowed"])
        module=importlib.util.spec_from_file_location(
            "en_v6_saved_forensics",HERE/"audit_saved_v6_ctc.py")
        audit=importlib.util.module_from_spec(module)
        module.loader.exec_module(audit)
        self.assertEqual(audit.SOURCE_SHA,
                         result["original_source_zip_sha256"])
        self.assertEqual(audit.PAIR_SHA,
                         result["paired_result_zip_sha256"])
        # Pure invented frame values: independent greedy CTC collapse sanity.
        labels,collapsed=audit.greedy([[0.,1.,0.,0.],
                                       [0.,1.,0.,0.],
                                       [2.,0.,0.,0.],
                                       [0.,0.,3.,0.],
                                       [0.,0.,0.,4.]])
        self.assertEqual(labels,[1,1,0,2,3])
        self.assertEqual(collapsed,[1,2,3])
        with self.assertRaises(ValueError):
            audit.npy(b"invalid")
        doc=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("14/14",doc)
        self.assertIn("5/6",doc)
        self.assertIn("without performing any additional model forward",doc)

    def test_v6_r2_trained_b2_research_nonpromotion_and_suffix_followup(self):
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        r=q["experimental_followup"]
        b=r["B2"]
        self.assertEqual(b["status"],"ACTUAL_TRAINED_RESEARCH_NO_PROMOTION")
        self.assertEqual(b["run_id"],44648437304)
        self.assertEqual(b["artifact_id"],14589303986)
        self.assertEqual(b["actual_new_optimizer_updates"],256)
        self.assertEqual(b["train_source_groups"],35)
        self.assertEqual(b["train_only_probe_count"],12)
        self.assertEqual(b["train_only_initial_argmax_hey"],12)
        self.assertEqual(b["train_only_prefix_blank_argmax_fraction"],0.991071)
        self.assertEqual(b["c11_numeric_parity"],"NOT_RUN")
        self.assertFalse(b["product_promotion_allowed"])
        e=r["reproduced_exposed_dev_diagnostic"]
        self.assertEqual(e["positive_originals"],6)
        self.assertEqual(e["ordinary_originals"],8)
        self.assertEqual(e["original_positive_hits"],{"B0":5,"B1":6,"B2":6})
        self.assertEqual(e["half_gain_positive_hits"],{"B0":1,"B1":1,"B2":3})
        self.assertEqual(e["half_gain_ordinary_false_events"],{"B0":0,"B1":0,"B2":1})
        self.assertEqual(e["one_second_prefix_new_hey_after_first_0p8s_positive"],
                         {"B0":0,"B1":0,"B2":0})
        self.assertTrue(e["derived_conditions_not_independent"])
        self.assertFalse(e["model_selection_allowed"])
        b3=r["B3"]
        self.assertEqual(b3["status"],"ACTUAL_TRAINED_SUFFIX_CTC_RESEARCH_ONLY")
        self.assertEqual(b3["protected_main_run"],44651053897)
        self.assertEqual(b3["actual_new_optimizer_updates"],256)
        self.assertEqual(b3["artifact_id"],14590093798)
        self.assertEqual(b3["actual_pt_sha256"],"682e2689e82aa91d850516c06b2be61efc64731cb1dee3b70a7d2a8e01925a46")
        self.assertEqual(b3["actual_pt_member"],"models/mero43-onset256.pt")
        self.assertEqual(b3["in_sample_first_frame_blank"],12)
        self.assertEqual(b3["in_sample_first_frame_hey"],0)
        self.assertEqual(b3["fresh_independent_eval"],"NOT_RUN")
        self.assertEqual(b3["c11_parity"],"PASS_REAL_ORIGINAL_PCM_28_CASES_PT_GCC_CLANG")
        self.assertEqual(b3["arm32_qemu_parity"],"PASS_REAL_CORTEX_A32_QEMU_28_CASES")
        parity=b3["b3_software_parity"]
        self.assertEqual(parity["actions_run"],44653612830)
        self.assertEqual(parity["run_main_sha"],"acbd6b2bab42374d2125e93537e040bc32b9c1f7")
        self.assertEqual(parity["artifact_id"],14593110591)
        self.assertEqual(parity["artifact_sha256"],
                         "f288798c50a85cce0a2fef22b7006d71237f53afec7dadbdbbe0e610fd424036")
        self.assertEqual(parity["original_audio_count"],14)
        self.assertEqual(parity["total_case_count"],28)
        self.assertEqual(parity["observed_max_abs_logit"],0.000091552734375)
        self.assertTrue(parity["full_ctc_token_and_event_clock_parity"])
        self.assertTrue(parity["reused_previously_exposed_synthetic_dev_only"])
        self.assertFalse(parity["product_promotion_allowed"])
        self.assertEqual(parity["physical_ssc305"],"NOT_RUN")
        self.assertEqual(parity["real_far_per_hour"],"NOT_MEASURED")
        self.assertIn("B3 PyTorch", (ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text())
        self.assertIn("software numerical parity", (ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text())
        self.assertFalse(b3["product_promotion_allowed"])
        continuous=r["B3_continuous_exposed_dev"]
        self.assertEqual(continuous["actions_run"],44658362723)
        self.assertEqual(continuous["artifact_id"],14594762757)
        self.assertEqual(continuous["artifact_zip_sha256"],
                         "045c022a0d57a8750d289da10d307ceb50ad5e512120f7f31209bd0df62151c1")
        self.assertEqual(continuous["main_sha"],"4995bfe0813f4bd6b65fa75a9c6764b14d64bd4e")
        self.assertEqual(continuous["originals_reused"],14)
        self.assertEqual(continuous["unknown_excluded"],18)
        self.assertFalse(continuous["clip_state_reset"])
        self.assertEqual(continuous["observed"]["mixed"]["positive_segments_with_event"],5)
        self.assertEqual(continuous["observed"]["reverse"]["positive_segments_with_event"],6)
        self.assertEqual(continuous["observed"]["ordinary_only"]["total_events"],0)
        self.assertEqual(continuous["observed"]["silence_5s"]["total_events"],0)
        self.assertEqual(continuous["only_order_sensitive_known_positive"],
                         "merov6dev8-490-mero-slow")
        self.assertTrue(continuous["same_positive_detected_when_reversed"])
        self.assertTrue(continuous["same_positive_missed_in_mixed"])
        self.assertTrue(continuous["cross_compiler_event_clock_equal"])
        self.assertFalse(continuous["independent_development_quality"])
        self.assertTrue(continuous["synthetic_concatenation_cannot_estimate_far_per_hour"])
        self.assertEqual(continuous["physical_ssc305"],"NOT_RUN")
        self.assertFalse(continuous["model_selection_allowed"])
        self.assertFalse(continuous["product_promotion_allowed"])
        gain=r["B3_gain_context_exposed_dev"]
        self.assertEqual(gain["run_id"],44662162126)
        self.assertEqual(gain["main_sha"],"db0c4b699b16fcd765b430702a8f786715529eb5")
        self.assertEqual(gain["artifact_id"],14595464491)
        self.assertEqual(gain["artifact_zip_sha256"],
                         "0ba7cd287afcedbbd7625b6987cc89dbeb2c8717c1506b905e8a01671e9ea3cb")
        self.assertEqual(gain["original_source_count"],14)
        self.assertEqual(gain["excluded_unknown"],18)
        self.assertEqual(gain["derived_gain_conditions"],[1,0.75,0.5])
        self.assertEqual([x["positive_hits"] for x in gain["gain_results"]],[5,4,1])
        self.assertEqual([x["positive_without_meh_argmax"] for x in gain["gain_results"]],[0,2,5])
        self.assertEqual([x["ordinary_any_events"] for x in gain["gain_results"]],[0,0,0])
        self.assertEqual(gain["source_490_gain_1_frame_argmax_hey"],0)
        self.assertEqual(gain["source_490_gain_075_event_count"],1)
        self.assertEqual(len(gain["controlled_predecessor_cases"]),4)
        self.assertTrue(all(x["target_events"]==0
                            and x["hey_argmax_frames"]==0
                            for x in gain["controlled_predecessor_cases"]))
        self.assertEqual(gain["max_gap_host_cli_seconds"],62.5)
        self.assertTrue(gain["unsafe_to_infer_6_of_6_reverse_are_single_phrase"])
        self.assertFalse(gain["model_selection_allowed"])
        self.assertFalse(gain["decoder_policy_selection_allowed"])
        self.assertFalse(gain["product_promotion_allowed"])
        self.assertEqual(gain["natural_far_per_hour"],"NOT_MEASURED")
        self.assertEqual(gain["physical_ssc305"],"NOT_RUN")
        self.assertIn("Real B3 C11 gain and predecessor diagnostics",
                      (ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text())

        self.assertIn("Real B3 C11 continuous-state diagnostic",
                      (ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text())

        report=r["B3_exposed_mechanism_diagnostic"]
        self.assertEqual(report["full_clip_positive_hits_original"],
                         {"B0":5,"B1":6,"B2":6,"B3":5})
        self.assertEqual(report["full_clip_positive_hits_half_gain"],
                         {"B0":1,"B1":1,"B2":3,"B3":1})
        self.assertEqual(report["ordinary_false_events_half_gain"],
                         {"B0":0,"B1":0,"B2":1,"B3":0})
        self.assertEqual(report["original_first_frame_argmax_hey_counts_of_14"],
                         {"B0":14,"B1":14,"B2":14,"B3":0})
        self.assertEqual(report["one_second_silence_prefix_positive_new_hey_after_0p8sec_of_6"],
                         {"B0":0,"B1":0,"B2":0,"B3":5})
        self.assertTrue(report["derived_prefix_does_not_increase_independent_denominator"])
        self.assertFalse(report["model_selection_allowed"])
        self.assertEqual(r["next_experiment"]["completed_data_pr"],275)
        self.assertEqual(r["next_experiment"]["recovery_data_pr"],276)
        self.assertFalse(r["next_experiment"]["model_promotion_allowed"])
        self.assertFalse(q["promotion"]["product_promotion_allowed"])

    def test_v6_real_b5_dev504_frozen_negative_quality_evidence(self):
        q=json.loads((ROOT/"research/english_v5_mero/V6_QUALITY_EVIDENCE.json").read_text())
        e=q["experimental_followup"]["B4_B5_DEV504_frozen_research"]
        self.assertEqual(e["status"],
            "ACTUAL_FROZEN_DEV504_PAIRED_B5_EARLY_HEY_REJECTED_HALFGAIN_NO_PRODUCT_PROMOTION")
        self.assertEqual(e["data_pr_chain"],[286,287,288,289,290,291])
        self.assertEqual(e["trained_b5"]["actual_optimizer_updates"],384)
        self.assertTrue(e["trained_b5"]["control_tensor_matches_B4_half"])
        self.assertEqual(e["source"]["actual_observations"],160)
        self.assertEqual((e["source"]["qualified_positive"],
                          e["source"]["qualified_ordinary"],
                          e["source"]["unknown_excluded"],
                          e["source"]["qualified_development_source_groups"]), (5,8,19,3))
        self.assertFalse(e["source"]["human_gold"])
        receipt=e["frozen_quality"]
        self.assertEqual(receipt["run"],44700786677)
        self.assertEqual(receipt["artifact_id"],14611963808)
        self.assertEqual(receipt["artifact_zip_size_bytes"],39379)
        self.assertEqual(receipt["artifact_zip_sha256"],
          "67267fcdf78535a75854645de60e7ad662aaa5016788b62e9901c1f073e9b016")
        self.assertEqual(receipt["actual_model_forward_conditions"],117)
        self.assertEqual([row["B4_half_hits"] for row in receipt["gains"]],[5,5,3])
        self.assertEqual([row["B5_control_hits"] for row in receipt["gains"]],[5,5,3])
        self.assertEqual([row["B5_early_hey_hits"] for row in receipt["gains"]],[5,5,2])
        self.assertTrue(all(row["ordinary_any_events_each_model"]==0
                            and row["ordinary_n"]==8 for row in receipt["gains"]))
        self.assertTrue(receipt["gain_variants_are_derived_not_independent"])
        self.assertTrue(receipt["B5_early_hey_worse_than_B4_half_at_half_gain"])
        self.assertEqual(receipt["B5_half_gain_positive_without_meh_argmax"],1)
        self.assertEqual(e["previous_recovery"]["failed_run"],44698504736)
        self.assertFalse(e["decision"]["model_selection_allowed"])
        self.assertFalse(e["decision"]["product_promotion_allowed"])
        self.assertTrue(e["decision"]["B0_c11_sdk_remains_frozen"])
        self.assertEqual(e["qualification"]["physical_ssc305"],"NOT_RUN")
        self.assertEqual(e["qualification"]["natural_far_per_hour"],"NOT_MEASURED")
        documentation=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("Real B4/B5 post-training DEV504 frozen-model comparison",documentation)
        self.assertIn("reject B5-EarlyHEY for promotion",documentation)

    def test_v6_b6_real_posttrain_dev512_mixed_gain_and_ordinary_false_wake(self):
        q=json.loads((ROOT/"research/english_v5_mero/V6_QUALITY_EVIDENCE.json").read_text())
        r=q["experimental_followup"]["B4_B6_DEV512_frozen_research"]
        self.assertEqual(r["status"],
            "REAL_126_POST_B6_DEV512_PAIRED_DIAGNOSTIC_B6_UNSAFE_FOR_PROMOTION")
        self.assertEqual(r["data_pr_chain"],[293,294,295,296,297])
        t=r["trained_B6"]
        self.assertEqual(t["run"],44704535156)
        self.assertEqual(t["actual_train_updates"],384)
        self.assertEqual(t["control_replay"],"PASS_EXACT_B4_HALF_TENSOR_REPLAY")
        self.assertTrue(t["optimization_is_train_only"])
        self.assertEqual(t["development_gradients"],0)
        s=r["source"]
        self.assertEqual(s["new_speaker_indices"],[512,519])
        self.assertEqual(s["original_pcm_count"],32)
        self.assertEqual(s["native_blind_completed_observations"],160)
        self.assertEqual((s["machine_positive_originals"],s["machine_ordinary_originals"],
                          s["unknown_excluded_originals"],
                          s["qualified_development_source_groups"]),(6,8,18,5))
        self.assertFalse(s["human_gold"])
        a=r["frozen_quality"]
        self.assertEqual(a["run"],44710802470)
        self.assertEqual(a["original_result_artifact_id"],14616493798)
        self.assertEqual(a["original_result_zip_bytes"],41502)
        self.assertEqual(a["original_result_zip_sha256"],
            "b900473e57a5b53793a42020838371c1c12f4ee70d73480f2f68c03aab37801f")
        self.assertEqual(a["actual_model_forward_conditions"],126)
        self.assertTrue(a["B4_half_B6_control_bit_identical_weights"])
        self.assertTrue(a["gains_are_derived_and_do_not_increase_denominator"])
        self.assertEqual([x["B4_half_hits"] for x in a["gains"]],[3,4,1])
        self.assertEqual([x["B6_control_hits"] for x in a["gains"]],[3,4,1])
        self.assertEqual([x["B6_consistency_hits"] for x in a["gains"]],[5,3,1])
        self.assertEqual([x["B6_consistency_ordinary_events"] for x in a["gains"]],[1,0,0])
        self.assertEqual([x["B6_positive_missing_MEH_winner"] for x in a["gains"]],[0,0,1])
        self.assertEqual(a["B6_normal_gain_ordinary_false_event_on_synthetic_negative"],1)
        self.assertTrue(a["B6_half_gain_not_better_than_B4"])
        self.assertTrue(a["B6_075_gain_regressed_vs_B4"])
        self.assertFalse(r["decision"]["product_promotion_allowed"])
        self.assertTrue(r["decision"]["B0_only_authenticated_installed_SSC305_C11_SDK"])
        self.assertEqual(r["next_evidence"]["physical_SSC305"],"NOT_RUN")
        self.assertEqual(r["next_evidence"]["continuous_natural_far_per_hour"],"NOT_MEASURED")
        self.assertEqual(r["next_evidence"]["independent_LOCKED"],"NOT_RUN")
        forensic=r["next_evidence"]
        self.assertEqual(forensic["forensics_data_pr"],298)
        self.assertEqual(forensic["forensics_run_id"],44718953294)
        self.assertEqual(forensic["forensics_artifact_id"],14619669982)
        self.assertEqual(forensic["forensics_zip_sha256"],
            "25351b75c0bfe4248ce4d62774dfa1ab207afeeceb5422e935116e013bfc791e")
        self.assertEqual(forensic["forensics_status"],
            "PASS_IMMUTABLE_B6_126_CASE_CTC_FORENSICS_RESEARCH_ONLY")
        self.assertEqual(forensic["synthetic_ordinary_false_wake_source"],
            "merov6b6dev8-517-ordinary-time")
        self.assertEqual(forensic["positive_discordant_originals_by_gain"],
            {"1.0":2,"0.75":1,"0.5":0})
        self.assertEqual(forensic["actual_new_model_forwards"],0)
        self.assertFalse(forensic["source_level_ctc_path_causal_explanation_proven"])
        doc=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("Real B6 gain-consistency training and genuinely new DEV512 test",doc)
        self.assertIn("Reject automatic B6 model promotion",doc)

    def test_v6_b8_actual_trainonly_two_arms_not_a_product(self):
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        r=q["b8_frozen_b6_trainonly"]
        self.assertEqual(r["status"],
            "RESEARCH_B8_TRAINED_PAIRED_FROZEN_B6_PARENT_NO_PROMOTION")
        self.assertEqual((r["data_pr"],r["run_id"],r["original_artifact_id"]),
                         (301,44746571932,14634066012))
        self.assertEqual(r["run_conclusion"],"success")
        self.assertEqual(r["data_main_commit"],
            "453b26bdd4ab2bdc96b27fe0dfb9ac10bdd38711")
        self.assertEqual(r["original_artifact_zip_bytes"],1001683)
        self.assertEqual(r["original_artifact_zip_sha256"],
            "6015c6269f87654193d7350afd0c5b44f799f5f71b5303e41f2734c17006d15b")
        self.assertEqual(r["immutable_frozen_B6_parent_pt_sha256"],
            "0461ce14ff5ed6490e88801b23c9036ca63b2c302aee7e8d96cea26c3eaa9f04")
        self.assertEqual(r["total_real_optimizer_updates"],384)
        self.assertEqual(r["per_arm_optimizer_updates"],192)
        self.assertEqual(r["train_source_groups"],35)
        self.assertEqual(r["model_parameters"],43876)
        self.assertTrue(r["two_arms_same_job"])
        self.assertEqual((r["control_ordinary_ctc_weight"],
                          r["challenger_ordinary_ctc_weight"]),(0.60,0.85))
        self.assertEqual(r["control_pt_sha256"],
            "a5cc0935c51afa1f82faed48cd50286c5bb5a9d136b0b4f752c176beb76df1e1")
        self.assertEqual(r["challenger_pt_sha256"],
            "cc16b81f84e4f21c5347ca153f405ac41ed116e3eedfaeed5677d1a4bc86e22f")
        self.assertEqual(r["different_trained_float_values"],43755)
        self.assertEqual(r["B7_historical_replay"],"FAILED_UNCHANGED")
        self.assertEqual(r["new_tts_asr_phone_calls"],0)
        self.assertEqual(r["dev_model_forwards"],0)
        self.assertFalse(r["dev_pcm_in_gradients"])
        self.assertFalse(r["cal_locked_opened"])
        self.assertFalse(r["model_selection_allowed"])
        self.assertFalse(r["product_promotion_allowed"])
        self.assertEqual(r["independent_posttrain_DEV"],
                         "DONE_DEV520_SYNTHETIC_DIAGNOSTIC_ONLY")
        self.assertEqual(r["ssc305_physical"],"NOT_RUN")
        doc=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("## Real B8 frozen-parent paired TRAIN execution",doc)
        self.assertIn("43,755",doc)
        self.assertIn("not a bypass or recovery of B7",doc)

    def test_v6_b8_new_source_99_real_forwards_but_no_quality_promotion(self):
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        training=q["b8_frozen_b6_trainonly"]
        e=q["b8_dev520_frozen_three_way"]
        self.assertEqual(training["independent_posttrain_DEV"],
                         "DONE_DEV520_SYNTHETIC_DIAGNOSTIC_ONLY")
        self.assertEqual(e["status"],
                         "B8_NEW_SOURCE_FROZEN_THREE_WAY_DEV_DIAGNOSTIC_ONLY")
        self.assertEqual((e["data_pr_fix"],e["run_id"],e["original_result_artifact_id"]),
                         (306,44766393361,14645830993))
        self.assertEqual(e["data_main_commit"],
                         "0ac4c653a7ae6b3cf90812ce6bd0402b4ba0d04f")
        self.assertEqual(e["run_conclusion"],"success")
        self.assertEqual(e["original_result_zip_bytes"],49216)
        self.assertEqual(e["original_result_zip_sha256"],
                         "3f39922e0ec0aad5baa4ffc161c46ebe95d3507defe158442bb4a761e0f0eee1")
        self.assertEqual((e["prior_failed_first_run_id"],e["prior_failed_artifact_id"]),
                         (44764450043,14644170620))
        self.assertFalse(e["failed_run_replay_or_erasure"])
        self.assertEqual((e["source_original_count"],e["machine_positive_originals"],
                          e["machine_ordinary_originals"],e["unknown_excluded_originals"],
                          e["machine_qualified_source_groups"]),(32,3,8,21,3))
        self.assertFalse(e["independent_real_human_gold"])
        self.assertEqual(e["frozen_model_pt_sha256"]["B8_control"],
                         training["control_pt_sha256"])
        self.assertEqual(e["frozen_model_pt_sha256"]["B8_challenger"],
                         training["challenger_pt_sha256"])
        self.assertEqual(e["frozen_model_pt_sha256"]["B6_consistency"],
                         training["immutable_frozen_B6_parent_pt_sha256"])
        self.assertEqual(e["frozen_gain_factors"],[1.0,0.75,0.5])
        self.assertTrue(e["gains_are_derived_not_independent_samples"])
        self.assertEqual(e["real_frozen_model_forward_conditions"],
                         e["original_pcm_per_model_per_gain"] * len(e["frozen_gain_factors"]) * 3)
        self.assertEqual(e["real_frozen_model_forward_conditions"],99)
        for gain in ("1.0","0.75","0.5"):
            hits=e["positive_hits_by_gain"][gain]
            ordinary=e["ordinary_complete_false_event_clips_by_gain"][gain]
            self.assertEqual(set(hits),{"B6_consistency","B8_control","B8_challenger"})
            self.assertEqual(set(ordinary),set(hits))
            self.assertEqual(hits["B6_consistency"],3)
            self.assertEqual(hits["B8_challenger"],3)
            self.assertEqual(hits["B8_control"],2 if gain=="0.5" else 3)
            self.assertTrue(all(v==0 for v in ordinary.values()))
        self.assertFalse(e["B8_challenger_improvement_over_B6_proven"])
        self.assertEqual(e["new_optimizer_updates_during_evaluation"],0)
        self.assertFalse(e["model_selection_allowed"])
        self.assertFalse(e["product_promotion_allowed"])
        self.assertTrue(e["B0_only_installed_software_baseline"])
        self.assertEqual(e["independent_locked_test"],"NOT_RUN")
        self.assertEqual(e["b8_specific_c11_arm32_parity"],"NOT_RUN")
        self.assertEqual(e["ssc305_physical"],"NOT_RUN")
        self.assertEqual(e["human_far_field_frr"],"NOT_MEASURED")
        self.assertEqual(e["natural_far_per_hour"],"NOT_MEASURED")
        documentation=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("## B8 genuine frozen DEV520 three-way acoustic comparison",documentation)
        self.assertIn("FAILED BEFORE ANY QUALITY FORWARD",documentation)
        self.assertIn("99 model forward conditions",documentation)
        self.assertIn("does not outperform the frozen original B6",documentation)

    def test_v6_b9_actual_384_optimizer_updates_no_quality_promotion(self):
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        e=q["b9_half_gain_hey_presence_trainonly"]
        self.assertEqual(e["status"],
                         "RESEARCH_B9_REAL_HALF_GAIN_HEY_TRAIN_NO_PROMOTION")
        self.assertEqual((e["data_pr"],e["run_id"],e["original_artifact_id"]),
                         (307,44860855857,14689218171))
        self.assertEqual(e["data_main_commit"],
                         "846c745ebcee58a1beb27300ddcd7ec8e2178916")
        self.assertEqual(e["run_conclusion"],"success")
        self.assertEqual(e["original_artifact_zip_bytes"],1001753)
        self.assertEqual(e["original_artifact_zip_sha256"],
                         "1a8b270200e0c72ab1025f139d16abde43c209f142d72e71a7201b847e06a612")
        self.assertEqual(e["parent_B6_pt_sha256"],
                         q["b8_frozen_b6_trainonly"]["immutable_frozen_B6_parent_pt_sha256"])
        self.assertEqual(e["control_pt_sha256"],
                         "7dba86a3fcda6e5f05cb80b414dc372c70a5a03b3aee783f168441a4871e7655")
        self.assertEqual(e["challenger_pt_sha256"],
                         "d672dcc87ca9e5d2c6dcf5952251a3c40fe8e7956d3b7c8753667c3093761cea")
        self.assertEqual((e["frozen_model_geometry_parameters"],
                          e["train_original_rows"],e["train_source_groups"]),
                         (43876,79,35))
        self.assertTrue(e["same_job_same_parent"])
        self.assertEqual(e["matched_gain_factors"],[1,0.5])
        self.assertEqual(e["matched_prefix_samples"],[6400,12800,19200])
        self.assertEqual(e["single_changed_loss"],
                         "POSITIVE_TRAIN_HALF_GAIN_CLIP_HEY_PRESENCE")
        self.assertEqual((e["control_new_loss_weight"],
                          e["challenger_new_loss_weight"]),(0.0,0.03))
        self.assertEqual(e["optimizer_updates_per_arm"],192)
        self.assertEqual(e["actual_optimizer_updates_total"],384)
        self.assertEqual(e["different_trained_float_values"],43754)
        self.assertEqual(len(e["model_artifacts_exist"]),6)
        self.assertEqual(e["dev_gradients"],0)
        self.assertEqual(e["dev_model_forwards"],0)
        self.assertFalse(e["cal_locked_access"])
        self.assertEqual(e["B7_historical_replay"],"FAILED_UNCHANGED")
        self.assertEqual(e["b9_new_independent_dev"],
                         "DONE_DEV528_MACHINE_QA_SYNTHETIC_DIAGNOSTIC_ONLY")
        self.assertEqual(e["b9_c11_arm32_parity"],"NOT_RUN")
        self.assertEqual(e["ssc305_physical"],"NOT_RUN")
        self.assertEqual(e["natural_far_per_hour"],"NOT_MEASURED")
        self.assertFalse(e["model_selection_allowed"])
        self.assertFalse(e["product_promotion_allowed"])
        self.assertTrue(e["B0_only_installed_software_baseline"])
        doc=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("## B9 actually trained half-gain HEY-presence challenger",doc)
        self.assertIn("43,754 differing trained float32 values",doc)
        self.assertIn("it **blocks b9 promotion**",doc.lower())

    def test_v6_b9_new_dev528_192_real_forwards_false_wake_no_promotion(self):
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        e=q["b9_dev528_frozen_four_way"]
        self.assertEqual(e["status"],
                         "B9_NEW_SOURCE_FOUR_WAY_FROZEN_DEV_RESEARCH_DIAGNOSTIC_ONLY")
        self.assertEqual((e["data_pr_scoring"],e["data_pr_recovery"]),(311,312))
        self.assertEqual((e["first_failed_main_run_id"],e["first_failed_main_neural_job"],
                          e["first_failed_main_artifact_count"]),(44872555787,"skipped",0))
        self.assertEqual(e["recovery_main_commit"],
                         "d61c6f23bdc8c99fd6306cb2e3311e8910196442")
        self.assertEqual((e["scored_main_run_id"],e["scored_run_conclusion"],
                          e["scored_result_artifact_id"]),(44881040200,"success",14697439433))
        self.assertEqual((e["scored_result_zip_bytes"],e["scored_result_zip_sha256"]),
                         (94305,"87b378c67a4aaf161c948cf7a257304ea519ab9e8ea0151e6f0ca7075386f120"))
        self.assertEqual((e["original_source_count"],e["machine_positive_originals"],
                          e["machine_ordinary_originals"],e["unknown_originals_excluded"]),
                         (60,4,12,44))
        self.assertEqual(e["successful_native_observations"],299)
        self.assertEqual(e["intended_hey_mary_hard_negative_admitted"],0)
        self.assertEqual(e["gains"],[1,0.75,0.5])
        self.assertEqual(e["frozen_model_forward_conditions"],192)
        self.assertTrue(e["gain_variants_are_derived_not_independent"])
        models=set(e["frozen_model_pt_sha256"])
        self.assertEqual(models,{"B6_consistency","B8_challenger","B9_control","B9_challenger"})
        for gain,count in (("1.0",2),("0.75",2),("0.5",1)):
            self.assertEqual(set(e["model_positive_hits"][gain]),models)
            self.assertEqual(e["model_ordinary_false_or_extra_events"][gain],
                             dict.fromkeys(models,count))
            self.assertEqual(e["model_positive_hits"][gain]["B9_control"],
                             e["model_positive_hits"][gain]["B9_challenger"])
        self.assertEqual((e["model_positive_hits"]["0.5"]["B6_consistency"],
                          e["model_positive_hits"]["0.5"]["B9_control"]),(3,4))
        false=e["ordinary_false_originals"]
        self.assertEqual(len(false),2)
        self.assertEqual({v["requested_text"] for v in false.values()},
                         {"What time is it?"})
        self.assertEqual({v["qa_reason"] for v in false.values()},
                         {"BLIND_ORDINARY_NO_WAKE"})
        self.assertEqual({tuple(v["full_ctc_event_gains"]) for v in false.values()},
                         {(1,0.75,0.5),(1,0.75)})
        self.assertEqual(e["low_gain_hey_missing_original"]["at_0p5_B6_B8_ctc_collapsed"],
                         [2,3])
        self.assertEqual(e["low_gain_hey_missing_original"]["at_0p5_B9_control_and_challenger_ctc_collapsed"],
                         [1,2,3])
        self.assertFalse(e["B9_challenger_better_than_same_job_control"])
        self.assertFalse(e["human_gold"])
        self.assertFalse(e["model_selection_allowed"])
        self.assertFalse(e["product_promotion_allowed"])
        self.assertTrue(e["B0_only_installed_software_baseline"])
        self.assertEqual(e["natural_far_per_hour"],"NOT_MEASURED")
        self.assertEqual(e["b9_specific_c11_arm32_parity"],"NOT_RUN")
        self.assertEqual(e["physical_ssc305"],"NOT_RUN")
        doc=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("## B9 fresh DEV528 four-frozen result",doc)
        self.assertIn("What time is it?",doc)
        self.assertIn("B9 challenger is **not superior",doc)
        self.assertIn("B0 remains the only installed",doc)

    def test_v6_b10_384_train_and_72_real_new_dev_no_acoustic_promotion(self):
        e=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        b=e["b10_hardnegative_train_and_dev540"]
        self.assertEqual(b["status"],
            "B10_TRAIN_REAL_DEV540_SYNTHETIC_DIAGNOSTIC_EQUAL_TO_B9_NO_PROMOTION")
        self.assertEqual((b["source_pr"],b["observer_pr"],b["saved_admission_pr"],
                          b["paired_train_pr"],b["frozen_dev_pr"]),(313,314,315,316,317))
        self.assertEqual((b["native_observer_actual_successes"],
                          b["training_admitted_new_originals"],
                          b["development_machine_positive"],
                          b["development_machine_ordinary"],
                          b["development_unknown_excluded"]),(90,6,2,6,4))
        self.assertEqual(b["development_positive_speaker_indices"],[542,544])
        self.assertTrue(b["source_group_gate_6_train_2_development_pass"])
        self.assertEqual((b["train_run_id"],b["train_run_conclusion"],
                          b["trained_archive_artifact_id"]),(44987190871,"success",14740303244))
        self.assertEqual((b["trained_archive_bytes"],b["trained_archive_zip_sha256"]),
                         (1000738,"3c7247e301aa57ef442b116ad28dc3356e80b88942cea687fcebb8af8270b33d"))
        self.assertEqual((b["actual_optimizer_updates_total"],
                          b["per_arm_optimizer_updates"],
                          b["learned_float_differences"]),(384,192,43751))
        self.assertEqual((b["new_hardnegative_ctc_loss_weights"]["control"],
                          b["new_hardnegative_ctc_loss_weights"]["challenger"]),(0,0.08))
        self.assertEqual(b["dev_gradients"],0)
        self.assertEqual(b["dev_model_forwards_in_training"],0)
        self.assertEqual((b["frozen_dev_run_id"],b["frozen_dev_run_conclusion"],
                          b["frozen_dev_result_artifact_id"]),(44987753668,"success",14740860535))
        self.assertEqual((b["frozen_dev_result_zip_bytes"],b["frozen_dev_result_zip_sha256"]),
                         (33402,"94bb62520c2b426abcb6e661717e83699227051f848da840bc0b20f790eb6a11"))
        self.assertEqual((b["score_originals"],b["score_positive_originals"],
                          b["score_ordinary_originals"],b["score_real_frozen_model_forward_conditions"]),
                         (8,2,6,72))
        self.assertTrue(b["gain_versions_not_independent_originals"])
        self.assertEqual(b["score_gain_factors"],[1,0.75,0.5])
        for gain,positive in (("1.0",2),("0.75",2),("0.5",1)):
            self.assertEqual(b["positive_hits"][gain],dict.fromkeys(
                ("B9_parent","B10_control","B10_hard_negative"),positive))
            self.assertEqual(b["ordinary_false_or_extra_events"][gain],dict.fromkeys(
                ("B9_parent","B10_control","B10_hard_negative"),0))
        self.assertFalse(b["B10_challenger_better_than_same_job_control"])
        self.assertFalse(b["hardnegative_mechanism_quality_gain_proven"])
        self.assertFalse(b["human_gold"])
        self.assertFalse(b["model_selection_allowed"])
        self.assertFalse(b["product_promotion_allowed"])
        self.assertTrue(b["B0_remains_only_installed_C11_software_baseline"])
        self.assertEqual(b["physical_ssc305"],"NOT_RUN")
        self.assertEqual(b["natural_continuous_far_per_hour"],"NOT_MEASURED")
        documentation=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("## B10 genuine two-arm hard-negative TRAIN",documentation)
        self.assertIn("43,751 float values",documentation)
        self.assertIn("does not demonstrate an acoustic advantage",documentation)
        self.assertIn("do not select b10",documentation.lower())

    def test_b11_primary_gate_counts_distinct_informative_families(self):
        q = json.loads((HERE / "V6_QUALITY_EVIDENCE.json").read_bytes())
        b11 = q["b11_measured_hardnegative_independent_dev"]
        primary = b11["primary_dev"]
        self.assertEqual((primary["admitted"], primary["unknown_excluded"], primary["actual_model_forwards"]),
                         (23, 25, 276))
        self.assertEqual(primary["actual_model_forwards"],
                         primary["admitted"] * len(primary["fixed_gains"]) * len(primary["models_by_gain"]))
        self.assertEqual(primary["improved_families"], ["piper-libritts-p6317"])
        self.assertLess(len(primary["improved_families"]),
                        primary["minimum_improved_ordinary_families_against_both_original_gain"])
        self.assertEqual(primary["panel_gate"], "NO_PROMOTION")
        self.assertTrue(primary["positive_group_gate_passed"])
        self.assertEqual(primary["new_ordinary_conditions"], 0)
        scores = primary["models_by_gain"]
        self.assertEqual(scores["challenger"]["ordinary_false_clips"], [0, 0, 2])
        self.assertEqual(scores["B9"]["ordinary_false_clips"], [1, 5, 5])
        self.assertEqual(scores["B9"]["ordinary_events"], [1, 5, 6])
        trained = b11["matched_training"]
        self.assertEqual(sum(trained["draws_by_hard_family"].values()), trained["steps_per_arm"])
        self.assertEqual(trained["dev_cal_locked_forwards"], 0)
        self.assertEqual(trained["control_pt_sha256"],
                         q["b10_hardnegative_train_and_dev540"]["b10_same_job_control_pt_sha256"])
        self.assertFalse(b11["research_advancement"])
        self.assertFalse(b11["product_promotion"])
        self.assertEqual(q["b0_armhf_userspace_verification_20261123"]["physical_ssc305"], "NOT_RUN")

    def test_b12_primary_separates_half_gain_recovery_and_extra_events(self):
        quality = json.loads((HERE / "V6_QUALITY_EVIDENCE.json").read_bytes())
        b12 = quality["b12_tempo_independent_dev"]
        primary = b12["primary_dev"]
        self.assertEqual((primary["admitted"], primary["unknown_excluded"]), (23, 25))
        self.assertEqual(primary["actual_model_forwards"],
                         primary["admitted"] * len(primary["fixed_gains"]) * len(primary["models_by_gain"]))
        self.assertEqual(primary["minimum_recovered_faster_families_against_both_at_half_gain"], 2)
        self.assertEqual(primary["improved_families"], [])
        self.assertEqual(primary["lost_positive_group_conditions"], [])
        fast = primary["verified_faster_positive_half_gain_events"]
        self.assertEqual(set(fast), {"piper-libritts-p166", "piper-libritts-p2741"})
        for group, expected in (("piper-libritts-p166", 1), ("piper-libritts-p2741", 0)):
            self.assertEqual([fast[group][k] for k in ("B9", "control", "challenger")], [expected] * 3)
        scores = primary["models_by_gain"]
        self.assertEqual(scores["challenger"]["ordinary_false_clips"], scores["control"]["ordinary_false_clips"])
        self.assertEqual(scores["challenger"]["ordinary_events"], [3, 6, 4])
        self.assertEqual(scores["control"]["ordinary_events"], [3, 4, 4])
        self.assertEqual([(v["gain"], v["events"]["control"], v["events"]["challenger"])
                          for v in primary["new_ordinary_false_or_extra"]], [(0.75, 1, 2)] * 2)
        self.assertEqual(primary["panel_gate"], "NO_PROMOTION")
        self.assertEqual(b12["paired_training"]["historical_b10_control_different_float_values"], 21287)
        self.assertEqual(b12["paired_training"]["dev_cal_locked_forwards"], 0)
        self.assertEqual(primary["paired_replication_for_b12"], "NOT_OPENED_PRIMARY_GATE_FAILED")
        self.assertEqual(b12["installed_software_baseline"], "B0")
        self.assertFalse(b12["research_advancement"])
        self.assertFalse(b12["product_promotion"])

    def test_v6_b7_authentic_saved_control_replay_drift_never_promotes(self):
        q=json.loads((HERE/"V6_QUALITY_EVIDENCE.json").read_bytes())
        r=q["b7_exact_replay_forensics"]
        self.assertEqual(r["status"],
            "PASS_SAVED_TENSOR_DIFFERENCE_ONLY_NO_B7_CHALLENGER")
        self.assertEqual(r["data_pull_request"],300)
        self.assertEqual(r["data_main_commit"],
            "73b7003c58fd8ec1f01a25c8a30c1d46efc93bea")
        self.assertEqual((r["original_b6_run_id"],r["failed_b7_run_id"],
                          r["saved_drift_run_id"]),(44704535156,44721025043,44738689144))
        self.assertEqual((r["original_b6_artifact_id"],
                          r["failed_b7_control_artifact_id"],
                          r["saved_drift_artifact_id"]),(14615025178,14622635105,14629527557))
        self.assertEqual(r["saved_drift_zip_sha256"],
            "f72785e3013b4d159dd3e134b29e5c261615b074ec603173112a652712fb702a")
        self.assertTrue(r["source_identity_byte_equal"])
        self.assertTrue(r["model_parameter_names_equal"])
        self.assertEqual(r["total_tensor_values"],43876)
        self.assertEqual(r["different_tensor_values"],21946)
        self.assertAlmostEqual(r["global_max_absolute_difference"],1.594051718711853e-5)
        self.assertAlmostEqual(r["rms_difference"],7.846707500354542e-8)
        self.assertEqual(r["top_drift_tensor"],"layers.1.linear.weight")
        self.assertFalse(r["original_b6_exact_tensor_replay_passed"])
        self.assertFalse(r["b7_challenger_weight_exists"])
        self.assertEqual(r["new_optimizer_updates_during_forensics"],0)
        self.assertFalse(r["cal_locked_access"])
        self.assertEqual(r["numerical_drift_causal_explanation"],"NOT_PROVEN")
        self.assertFalse(r["training_recovery_permitted"])
        self.assertFalse(r["product_promotion_allowed"])
        self.assertTrue(r["B0_only_installed_software_baseline"])
        doc=(ROOT/"docs/ENGLISH_V6_MERO_EXECUTION.md").read_text()
        self.assertIn("B6_GAIN_KL_CONTROL_TENSOR_REPLAY_DRIFT_STOP",doc)
        self.assertIn("21,946",doc)
        self.assertIn("14629527557",doc)
        self.assertIn("Do **not** weaken exact tensor equality",doc)

    def test_real_train_intervals_and_weak_teacher_coverage(self):
        evidence = json.loads((HERE / "V6_QUALITY_EVIDENCE.json").read_bytes())
        followup = evidence["post_b12_source_and_teacher_diagnostics"]
        pair = evidence["paired_question_intervention"]
        self.assertEqual(pair["renderings"], 2 * pair["independent_fresh_piper_source_families"])
        self.assertEqual(sum(pair["coverage"].values()), 40)
        self.assertEqual(pair["admitted_originals"], {"text": 0, "ipa": 4})
        self.assertEqual(pair["exact_asr_votes"], {"text": 0, "ipa": 12})
        natural = followup["reviewed_real_train_windows"]
        self.assertEqual(natural["actual_forwards"], natural["owner_reviewed_intervals"] * len(natural["models"]))
        self.assertEqual(natural["samples_16khz"], 488880)
        self.assertEqual(natural["unique_originals"], 8)
        self.assertEqual(natural["full_utterance_forwards"], 0)
        self.assertEqual(natural["dev_cal_locked_forwards"], 0)
        self.assertIsNone(natural["field_far_per_hour"])
        self.assertEqual(natural["models"]["B9"]["events"], 11)
        self.assertTrue(set(natural["models"]["B0"]["speakers"]).isdisjoint(
            natural["models"]["B11_challenger"]["speakers"]))
        phone = followup["english_phone_teacher_train_readback"]
        self.assertEqual(phone["native_frame_arrays"], phone["originals"] * len(phone["observers"]))
        self.assertEqual(phone["populations"]["positive"]["both_full"], 3)
        self.assertEqual(phone["populations"]["fast"]["both_full"], 0)
        self.assertEqual(phone["populations"]["known_fast_half_miss"]["both_full"], 0)
        question = followup["source_question_diagnostic"]
        self.assertEqual(question["out_of_vocabulary_symbols"], [])
        self.assertEqual(question["text_symbols"].replace("ˌ", "ˈ").removesuffix("?"), question["direct_ipa_symbols"])

    def test_b13_natural_gain_and_protected_regressions(self):
        evidence = json.loads((HERE / "V6_QUALITY_EVIDENCE.json").read_bytes())
        trial = evidence["b13_reviewed_real_negatives"]
        train = trial["trained_arms"]
        score = trial["primary_score"]
        self.assertEqual(train["actual_optimizer_updates"], 384)
        self.assertEqual(train["dev_cal_locked_forwards"], 0)
        self.assertEqual(score["actual_forwards"], 4 * len(score["gains"]) * sum(score["denominators"].values()))
        self.assertEqual(sum(trial["synthetic_primary"]["observer_coverage"].values()), 239)
        self.assertEqual(sum(trial["natural_primary"]["observer_coverage"].values()), 120)
        self.assertEqual(len(score["human_readers_improved_against_both"]), 11)
        natural = score["summary"]["natural_ordinary"]
        self.assertEqual([natural[a]["events"][0] for a in ("B0", "B9", "control", "challenger")], [8, 34, 34, 5])
        self.assertEqual({r[0] for r in score["added_ordinary_events"]}, {"b13-primary-600-request"})
        self.assertEqual({r[0] for r in score["lost_positive_group_gains"]}, {"piper-libritts-p6446", "piper-libritts-p7258"})
        self.assertEqual(score["panel_gate"], "NO_PROMOTION")
        self.assertEqual(score["replication"], "NOT_OPENED_PRIMARY_GATE_FAILED")
        self.assertIsNone(score["natural_field_far_per_hour"])
        self.assertEqual(score["software_baseline"], "B0")

    def test_b14_positive_path_retention_trial_matches_frozen_sources(self):
        research = json.loads((HERE / "V6_QUALITY_EVIDENCE.json").read_bytes())
        trial = research["b14_positive_retention"]
        prior = trial["b13_train_positive_diagnostic"]
        trained = trial["paired_training"]
        primary = trial["primary_dev"]
        synth = trial["synthetic_source"]
        natural = trial["natural_source"]
        self.assertEqual(prior["actual_forwards"], 44 * 3 * 3)
        self.assertEqual(prior["groups_lost_vs_both_by_gain"], {"1.0": 4, "0.75": 3, "0.5": 1})
        self.assertEqual(prior["dev_cal_locked_forwards"], 0)
        self.assertTrue(trained["b13_control_all_tensors_bit_equal"])
        self.assertEqual(trained["actual_optimizer_updates"], 2 * 192)
        self.assertEqual(trained["train_steps_with_nonzero_aux"], 192)
        self.assertEqual(trained["job_total_optimizer_updates"],
                         trained["actual_optimizer_updates"] + trained["historical_replay_additional_updates"])
        self.assertEqual(trained["dev_cal_locked_forwards"], 0)
        self.assertFalse(trial["prior_control_attempt"]["challenger_started"])
        self.assertEqual(synth["source"]["run_id"], synth["screen"]["run_id"])
        self.assertEqual(synth["source"]["run_id"], 45111867692)
        self.assertEqual(synth["source"]["head_sha"], "b279c5c41bd5ac58e783c61f6d9a1de6e320b66e")
        self.assertEqual(synth["source"]["sha256"], "940d9bd7b4798094840d9d7fd1c7909c404428087f5ca8d8d5f8d181cc283a86")
        self.assertEqual(synth["screen"]["sha256"], "6eae37ab2498d9e51bd841298a35f498c8b7e8e4dc5e1d16e25e5be9aeac38e5")
        self.assertEqual(sum(synth["coverage"].values()), 5 * synth["originals"])
        self.assertEqual(sum(synth["source_tiers"].values()), synth["originals"])
        self.assertEqual(synth["originals"], 48)
        self.assertEqual(natural["source"]["head_sha"], natural["screen"]["head_sha"])
        self.assertEqual(natural["originals"], 2 * natural["source_groups"])
        self.assertEqual(primary["gains"], ["1.0", "0.75", "0.5"])
        self.assertEqual(primary["arrays"], 4 * 3 * (natural["eligible"] + 8 + 23))
        for arm in ("control", "challenger"):
            self.assertEqual(trained["parameters"][arm]["member_sha256"]["pt"], primary["model_pt_sha256"][arm])
        summary = primary["observed_by_gain"]
        for cohort, arms in summary.items():
            total = {"synthetic_ordinary": 23, "synthetic_positive": 8, "natural_ordinary": natural["eligible"]}[cohort]
            for values in arms.values():
                for hits, events in zip(values["with_event"], values["events"]):
                    self.assertLessEqual(hits, total)
                    self.assertLessEqual(hits, events)
        comparisons = zip(summary["natural_ordinary"]["challenger"]["events"],
                          summary["natural_ordinary"]["B0"]["events"])
        self.assertEqual(primary["natural_above_B0_gains"], [
            gain for gain, (challenger, baseline) in zip(primary["gains"], comparisons)
            if challenger > baseline])
        assessment = trial["assessment"]
        recovered = {item[1] for item in primary["restored_positives"]}
        blockers = ["lost_positives", "extra_positive_events", "added_ordinary_events", "natural_above_B0_gains"]
        passed = (len(recovered) >= assessment["positive_recovery_family_min"] and
                  len(primary["natural_readers_improved_vs_B9"]) >= assessment["improved_reader_min"] and
                  not any(primary[name] for name in blockers))
        self.assertEqual(primary["panel_gate"], "PASS" if passed else "NO_PROMOTION")
        self.assertFalse(primary["released"])
        self.assertFalse(primary["physical_ssc305_measured"])
        self.assertIsNone(primary["continuous_field_far_per_hour"])
        self.assertIsNone(primary["field_3_5m_frr"])
        self.assertIsNone(primary["physical_word_end_to_callback_P95_ms"])
        self.assertEqual(primary["installed_software_baseline"], "B0")

    def test_english_v5_workflow_is_exactly_registered(self):
        manifest=json.loads((ROOT/"research/consolidation/source-retention-2026-10-07.json").read_bytes())
        workflow=".github/workflows/english-v5-mero-contract.yml"
        self.assertEqual(manifest["allowed_new_active_workflows"].count(workflow),1)
        identities=[row for row in manifest["current_added_active_workflows"]
                    if row["path"]==workflow]
        self.assertEqual(len(identities),1)
        record=identities[0]
        raw=(ROOT/workflow).read_bytes()
        self.assertEqual(record["mode"],"100644")
        self.assertEqual(record["bytes"],len(raw))
        self.assertEqual(record["sha256"],hashlib.sha256(raw).hexdigest())
        self.assertEqual(record["git_blob_sha1"],
            hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest())
        self.assertIn("english-v5-mero-contract.yml",
            (ROOT/"tools/verify_research_sources.py").read_text())

    def test_historical_v5_scope_and_current_v7_navigation(self):
        old=(ROOT/"research/english_stream_integration/ekws_research_stream.h").read_text()
        self.assertIn("EKWS_CLASSES 3u",old)
        self.assertIn("1 Hey Vosen, 2 Hey Mero",old)
        self.assertIn("V5.0", (ROOT/"docs/ENGLISH_V5_MERO_ONLY.md").read_text())
        # The retained V5 profile/decoder stays Mero-only. It must not force
        # that historical selection to replace the current V7 research entry.
        for name in ("README.md", "README.zh-CN.md"):
            with self.subTest(readme=name):
                entry=(ROOT/name).read_text().split("\n\n",2)[1]
                for value in ("V7", "Hey Mero", "Hey Vosen",
                              "configs/research/english-kws-dual-track-v7-training-plan.json",
                              "research/english_kws_v7/handoff/README.md",
                              "research/english_kws_v7/R35_ENTRY.md"):
                    self.assertIn(value,entry)
                self.assertNotIn("V5.0 active target",entry)
                self.assertNotIn("英文 V5.0 唯一唤醒词",entry)


if __name__=="__main__":
    unittest.main()
