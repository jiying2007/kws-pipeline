"""Synthetic arrays/phone-run tests only; never construct or run a model."""
from __future__ import annotations

import copy
import struct
import sys
import tempfile
from pathlib import Path
import unittest

from . import decoder, format as codec, model, protocol, train

UNITS = ["_CTC_BLANK_", "b", "d", "eɪ", "f", "h", "i", "k", "l", "m", "n", "oʊ", "p", "s", "t", "uː", "v", "w", "z", "æ", "ɑ", "ə", "ɛ", "ɹ", "ʃ", "ʌ"]


def values(token, margin=2.0):
    result = [0.0] * 26
    result[token] = margin
    return result


def feed(dec, token, margin=2.0):
    frame = dec.next_frame
    return dec.accept(values(token, margin), frame, dec.segment_start + 512 + 160 * frame)


class CodecTests(unittest.TestCase):
    def fixture(self):
        import numpy as np
        state = {name: np.zeros(shape, np.float32) for name, shape in codec.STATE_LAYOUT}
        bank = np.zeros((257, 40), np.float32)
        bank[10, :] = 1.0
        mean, scale = np.zeros(40, np.float32), np.ones(40, np.float32)
        return np, state, bank, mean, scale

    def test_candidate_vocab_protocol_bound_roundtrip_and_geometry(self):
        np, state, bank, mean, scale = self.fixture()
        state["output.bias"][25] = 3.25
        raw = codec.pack_arrays(state, bank, mean, scale, 2, "1" * 64, "2" * 64, np)
        self.assertEqual(len(raw), 225640)
        self.assertEqual(raw[:8], b"KWSPH001")
        self.assertEqual(struct.unpack("<III", raw[8:20]), (1, 160, 2))
        restored, b, m, s = codec.unpack_arrays(raw, 2, "1" * 64, "2" * 64, np)
        self.assertEqual(float(restored["output.bias"][25]), 3.25)
        self.assertTrue(np.array_equal(b, bank) and np.array_equal(m, mean) and np.array_equal(s, scale))
        for candidate, vocab, proto in ((1, "1" * 64, "2" * 64), (2, "3" * 64, "2" * 64), (2, "1" * 64, "4" * 64)):
            with self.assertRaises(ValueError):
                codec.unpack_arrays(raw, candidate, vocab, proto, np)

    def test_old_identity_wrong_head_padding_and_nonfinite_rejected(self):
        np, state, bank, mean, scale = self.fixture()
        raw = codec.pack_arrays(state, bank, mean, scale, 1, "1" * 64, "2" * 64, np)
        for altered in (b"KWSV7C01" + raw[8:], raw[:132] + b"\x01" + raw[133:], raw[:-4]):
            with self.assertRaises(ValueError):
                codec.unpack_arrays(altered, 1, "1" * 64, "2" * 64, np)
        state["output.weight"] = np.zeros((4, 96), np.float32)
        with self.assertRaises(ValueError):
            codec.pack_arrays(state, bank, mean, scale, 1, "1" * 64, "2" * 64, np)
        state["output.weight"] = np.full((26, 96), np.nan, np.float32)
        with self.assertRaises(ValueError):
            codec.pack_arrays(state, bank, mean, scale, 1, "1" * 64, "2" * 64, np)


class RequestTests(unittest.TestCase):
    def test_native_projection_is_stress_sensitive_and_condition_free(self):
        self.assertEqual(protocol.project_native_tokens("coqui-fastpitch-vctk-hifigan-v2", ["h", "e", "ɪ", " ", "r", "o", "ʊ"]), ["h", "eɪ", "ɹ", "oʊ"])
        self.assertEqual(protocol.project_native_tokens("paddlespeech", ["AH0", "AH1", "OW0", "OW1"]), ["ə", "ʌ", "oʊ", "oʊ"])
        with self.assertRaises(ValueError):
            protocol.project_native_tokens("paddlespeech", ["AH2"])

    def test_no_empty_or_blank_speech_targets_and_repeated_phone_feasibility(self):
        self.assertEqual(model.ctc_minimum_frames([1, 2, 2, 3]), 5)
        for target in ([], [0], [26], [True], [1.0]):
            with self.assertRaises(ValueError):
                model.ctc_minimum_frames(target)

    def test_source_balanced_fixed_2048_schedule_has_no_row_drops(self):
        counts = {(source, row): 0 for source in range(8) for row in range(12)}
        for step in range(1, 2049):
            counts[((step - 1) % 8, ((step - 1) // 8) % 12)] += 1
        self.assertEqual(set(counts.values()), {21, 22})
        self.assertTrue(all(sum(value for (source, row), value in counts.items() if source == group) == 256 for group in range(8)))

    def test_speech_cannot_enter_procedural_blank_loss(self):
        for provenance in ("UNKNOWN", "noisy_native_request", "speech", ""):
            with self.assertRaisesRegex(ValueError, "BLANK_LOSS_ONLY_FOR_PROGRAMMATIC_NOISE"):
                model.procedural_blank_loss(None, provenance, None)

    def test_forward_budget_is_checked_before_any_callable(self):
        called = []
        with tempfile.TemporaryDirectory(prefix="weak_phone_no_nn_counts_") as directory:
            counts = train.Counts(Path(directory) / "toy-journal.jsonl")
            try:
                for role, maximum in (("noisy_native_request", 2048), ("procedural_non_speech", 2048), ("export_parity", 96)):
                    counts.values["forwards_started"][role] = maximum
                    with self.assertRaisesRegex(ValueError, "FORWARD_ALLOWANCE_EXHAUSTED"):
                        counts.forward(role, lambda value: called.append(value), None)
            finally:
                counts.close()
        self.assertEqual(called, [])


class DecoderTests(unittest.TestCase):
    def test_low_margin_intrusion_is_not_deleted(self):
        dec = decoder.GreedyPhoneDecoder(2, UNITS)
        sequence = list(dec.target[:3]) + [1] + list(dec.target[3:])
        results = [feed(dec, token, 0.25 if index == 3 else 2.0) for index, token in enumerate(sequence)]
        self.assertFalse(any(result["event"] for result in results))
        self.assertIn(1, [run["token"] for run in dec.runs])

    def test_last_run_may_reach_margin_later_but_can_fire_only_once(self):
        dec = decoder.GreedyPhoneDecoder(2, UNITS)
        for token in dec.target[:-1]:
            self.assertIsNone(feed(dec, token)["event"])
        self.assertIsNone(feed(dec, dec.target[-1], 0.5)["event"])
        result = feed(dec, dec.target[-1], 1.0)
        self.assertEqual(result["event"]["available_after_sample"], 512 + 160 * 6)
        for _ in range(110):
            self.assertIsNone(feed(dec, dec.target[-1], 3.0)["event"])
        self.assertEqual(dec.events, 1)

    def test_blank_separates_identical_runs_and_argmax_ties_choose_lowest(self):
        dec = decoder.GreedyPhoneDecoder(2, UNITS)
        feed(dec, 5)
        feed(dec, 0)
        feed(dec, 5)
        self.assertEqual([r["token"] for r in dec.runs], [5, 5])
        result = dec.accept([0.0] * 26, dec.next_frame, 512 + 160 * dec.next_frame)
        self.assertEqual(result["argmax"], 0)

    def test_span160_passes_and161_fails(self):
        for final_frame, expected in ((159, True), (160, False)):
            dec = decoder.GreedyPhoneDecoder(2, UNITS)
            for token in dec.target[:-1]:
                feed(dec, token)
            while dec.next_frame < final_frame:
                feed(dec, 0)
            self.assertEqual(feed(dec, dec.target[-1])["event"] is not None, expected)

    def test_expiry_preserves_ctc_repeat_memory(self):
        dec = decoder.GreedyPhoneDecoder(2, UNITS)
        for _ in range(170):
            feed(dec, 5)
        self.assertEqual(dec.runs, [])
        self.assertEqual(dec.previous_argmax, 5)
        feed(dec, 0)
        feed(dec, 5)
        self.assertEqual(len(dec.runs), 1)

    def test_cooldown_consumes_suppressed_match_and_cannot_delay_fire(self):
        dec = decoder.GreedyPhoneDecoder(2, UNITS)
        for token in dec.target:
            feed(dec, token)
        feed(dec, 0)
        second = [feed(dec, token) for token in dec.target]
        self.assertTrue(second[-1]["cooldown_suppressed"])
        for _ in range(110):
            self.assertIsNone(feed(dec, dec.target[-1])["event"])
        self.assertEqual((dec.events, dec.suppressed), (1, 1))
        feed(dec, 0)
        third = [feed(dec, token) for token in dec.target]
        self.assertIsNotNone(third[-1]["event"])

    def test_clock_and_discontinuity_reset(self):
        dec = decoder.GreedyPhoneDecoder(1, UNITS)
        feed(dec, 5)
        with self.assertRaises(ValueError):
            dec.accept(values(3), 2, 832)
        with self.assertRaises(ValueError):
            dec.accept(values(3), 1, 673)
        dec.discontinuity(1000)
        self.assertEqual((dec.next_frame, dec.previous_argmax, dec.runs, dec.last_event_sample, dec.events, dec.suppressed), (0, None, [], None, 0, 0))
        self.assertEqual(feed(dec, 5)["argmax"], 5)
        self.assertEqual(dec.last_available_sample, 1512)

    def test_double_margin_does_not_round_weak_frame_up_to_one(self):
        import numpy as np
        dec = decoder.GreedyPhoneDecoder(2, UNITS)
        logits = np.full(26, -2.0, np.float32)
        logits[5], logits[1] = np.float32(1.0), np.float32(2.0 ** -25)
        result = dec.accept(logits, 0, 512)
        self.assertLess(result["margin"], 1.0)

    def test_no_neural_runtime_is_imported(self):
        for name in ("torch", "onnxruntime", "transformers"):
            self.assertNotIn(name, sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
