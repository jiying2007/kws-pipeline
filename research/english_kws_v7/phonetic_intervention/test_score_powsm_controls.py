"""Constructed file-format tests only; these are not acoustic model results."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import score_powsm_controls as s


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class ReceiptFixture:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # Deliberately keep blank at id 3, not at id 0.
        self.vocab = ['<unk>', '<pr>', '<na>', '<blank>', '/ɹ/', '/m/', '/v/', '/b/', '/r/', '/x/', 'ray']
        vocab_raw = (json.dumps(self.vocab, ensure_ascii=False) + '\n').encode()
        (self.root / 'token_list.json').write_bytes(vocab_raw)
        self.vocab_sha = sha(vocab_raw)
        self.inp = {'sample_id': 'fixture-a', 'file_sha256': '1' * 64, 'pcm_sha256': '2' * 64, 'sample_count': 16000}
        self.label = {'expected_native_token': '/ɹ/'}

    def tearDown(self):
        self.tmp.cleanup()

    def result(self, ids):
        raw = b''.join(struct.pack('<' + 'f' * len(self.vocab), *[2.0 if i == token else -1.0 for i in range(len(self.vocab))]) for token in ids)
        compressed = gzip.compress(raw, mtime=0)
        (self.root / 'c01.logits.f32le.gz').write_bytes(compressed)
        greedy = s.collapse(ids, 3)
        return {'schema': 'kws-powsm-control-native-v1', 'sample_id': self.inp['sample_id'], 'input_file_sha256': self.inp['file_sha256'], 'input_pcm_sha256': self.inp['pcm_sha256'],
                'prefix_frames': 2, 'blank_id': 3,
                'prefix_token_ids': [0, 1], 'original_input_sample_count': 16000,
                'padded_input_sample_count': 320000, 'decode_policy': s.DECODE_POLICY,
                'token_list': {'path': 'token_list.json', 'sha256': self.vocab_sha},
                'logits': {'path': 'c01.logits.f32le.gz', 'shape': [len(ids), len(self.vocab)], 'dtype': 'float32', 'byte_order': 'little', 'compression': 'gzip', 'raw_bytes': len(raw), 'raw_sha256': sha(raw), 'file_sha256': sha(compressed)},
                'argmax_ids': ids, 'greedy_native_ids': greedy, 'greedy_native_tokens': [self.vocab[i] for i in greedy]}

    def check(self, ids, label=None):
        return s.validate_result(self.root, self.result(ids), self.inp, label or self.label)


class NativeReceiptTests(ReceiptFixture, unittest.TestCase):
    def test_exact_phone_after_model_prefix(self):
        self.assertTrue(self.check([0, 1, 3, 4, 4, 3])['pass'])

    def test_prefix_frames_before_collapse_not_tokens(self):
        # Prefix and acoustic frame intentionally predict the same token.
        # Removing 2 greedy tokens would delete valid acoustic evidence.
        out = self.check([4, 4, 4, 4, 3])
        self.assertEqual(out['acoustic_native_ids'], [4])
        self.assertTrue(out['pass'])

    def test_preserves_bad_first_phone_insertion(self):
        out = self.check([0, 1, 7, 3, 4, 3])
        self.assertFalse(out['pass'])
        self.assertEqual(out['observed_first_native_token'], '/b/')

    def test_no_r_to_approximant_normalization(self):
        out = self.check([0, 1, 3, 8, 3])
        self.assertFalse(out['pass'])
        self.assertEqual(out['observed_first_native_token'], '/r/')

    def test_asr_output_remains_unresolved(self):
        out = self.check([0, 1, 3, 10, 3])
        self.assertFalse(out['pass'])
        self.assertEqual(out['reason'], 'NONPHONE_NATIVE_OUTPUT_UNRESOLVED')

    def test_late_special_token_cannot_be_filtered(self):
        out = self.check([0, 1, 4, 3, 0, 3])
        self.assertFalse(out['pass'])
        self.assertEqual(out['native_tokens'], ['/ɹ/', '<unk>'])

    def test_silence_empty_sequence(self):
        out = self.check([0, 1, 3, 3, 3], {'expected_native_token': None})
        self.assertTrue(out['pass'])

    def test_padded_tail_hallucination_not_cropped(self):
        out = self.check([0, 1, 3, 3, 3, 9], {'expected_native_token': None})
        self.assertFalse(out['pass'])
        self.assertEqual(out['native_tokens'], ['/x/'])

    def test_corrupt_compressed_bytes_rejected(self):
        record = self.result([0, 1, 3, 4])
        (self.root / 'c01.logits.f32le.gz').write_bytes(b'corrupt')
        with self.assertRaisesRegex(s.EvidenceError, 'LOGITS_FILE_SHA'):
            s.validate_result(self.root, record, self.inp, self.label)

    def test_changed_saved_argmax_rejected(self):
        record = self.result([0, 1, 3, 4])
        record['argmax_ids'][3] = 8
        with self.assertRaisesRegex(s.EvidenceError, 'SAVED_ARGMAX_MISMATCH'):
            s.validate_result(self.root, record, self.inp, self.label)

    def test_changed_native_greedy_rejected(self):
        record = self.result([0, 1, 3, 4])
        record['greedy_native_tokens'][-1] = '/r/'
        with self.assertRaisesRegex(s.EvidenceError, 'SAVED_NATIVE_GREEDY_MISMATCH'):
            s.validate_result(self.root, record, self.inp, self.label)

    def test_wrong_blank_id_rejected(self):
        record = self.result([0, 1, 3, 4])
        record['blank_id'] = 0
        with self.assertRaisesRegex(s.EvidenceError, 'BLANK_TOKEN_IDENTITY'):
            s.validate_result(self.root, record, self.inp, self.label)

    def test_frozen_structural_metadata_cannot_drift(self):
        cases = [('schema', 'different', 'ROW_RESULT_SCHEMA'),
                 ('decode_policy', 'phone_only', 'ROW_DECODE_POLICY'),
                 ('original_input_sample_count', 15999, 'ORIGINAL_SAMPLE_COUNT'),
                 ('padded_input_sample_count', 16000, 'PADDED_SAMPLE_COUNT'),
                 ('prefix_token_ids', [1, 0], 'PREFIX_TOKEN_IDENTITY')]
        for field, replacement, reason in cases:
            with self.subTest(field=field):
                record = self.result([0, 1, 3, 4])
                record[field] = replacement
                with self.assertRaisesRegex(s.EvidenceError, reason):
                    s.validate_result(self.root, record, self.inp, self.label)

    def test_path_escape_rejected(self):
        record = self.result([0, 1, 3, 4])
        record['logits']['path'] = '../outside.gz'
        with self.assertRaisesRegex(s.EvidenceError, 'MEMBER_PATH_ESCAPE'):
            s.validate_result(self.root, record, self.inp, self.label)

    def test_nonfinite_saved_logits_rejected(self):
        record = self.result([0, 1, 3, 4])
        raw = bytearray(gzip.decompress((self.root / 'c01.logits.f32le.gz').read_bytes()))
        struct.pack_into('<f', raw, 0, float('nan'))
        compressed = gzip.compress(raw, mtime=0)
        (self.root / 'c01.logits.f32le.gz').write_bytes(compressed)
        record['logits']['raw_sha256'] = sha(raw)
        record['logits']['file_sha256'] = sha(compressed)
        with self.assertRaisesRegex(s.EvidenceError, 'LOGITS_NONFINITE'):
            s.validate_result(self.root, record, self.inp, self.label)


class CompleteDenominatorTests(ReceiptFixture, unittest.TestCase):
    """Synthetic output receipts only; no real frozen input/label files are used."""

    def make_run(self):
        inputs, labels, rows = [], {}, []
        for index, sample_id in enumerate(s.EXPECTED_IDS):
            inp = {'sample_id': sample_id, 'file_sha256': '1' * 64, 'pcm_sha256': '2' * 64, 'sample_count': 16000}
            inputs.append(inp)
            expected = '/ɹ/' if index < 8 else None
            labels[sample_id] = {'expected_native_token': expected, 'original_control': 'constructed-fixture'}
            record = self.result([0, 1, 3, 4 if index < 8 else 3, 3])
            record['sample_id'] = sample_id
            old = self.root / record['logits']['path']
            path = self.root / f'{sample_id}.full.logits.f32le.gz'
            path.write_bytes(old.read_bytes())
            record['logits']['path'] = path.name
            record_raw = (json.dumps(record, ensure_ascii=False) + '\n').encode()
            result_path = self.root / f'{sample_id}.result.json'
            result_path.write_bytes(record_raw)
            rows.append({'sample_id': sample_id, 'input_file_sha256': inp['file_sha256'], 'input_pcm_sha256': inp['pcm_sha256'], 'status': 'COMPLETED', 'forward_started': True, 'forward_returned': True, 'output': {'path': result_path.name, 'sha256': sha(record_raw)}})
        receipt = {'schema': 'kws-powsm-run-return-v1', 'task_id': s.TASK_ID,
                   'input_manifest_sha256': s.INPUT_SHA256, 'model_revision': s.MODEL_REVISION,
                   'weight_sha256': s.WEIGHT_SHA256, 'started': True, 'returned': True,
                   'status': 'COMPLETED', 'model_initialization_attempts': 1,
                   'model_initialization_returns': 1, 'rows': rows}
        config_raw = b'constructed file-format fixture; not model configuration\n'
        (self.root / 'resolved-config.yaml').write_bytes(config_raw)
        frozen = {'schema': 'kws-powsm-frozen-run-v1', 'task_id': s.TASK_ID,
                  'input_manifest_sha256': s.INPUT_SHA256, 'input_manifest': {'inputs': inputs},
                  'model_initializations_before_freeze': 0, 'observer_calls_before_freeze': 0,
                  'binding': {'task_id': s.TASK_ID, 'input_manifest_sha256': s.INPUT_SHA256,
                              'free_compute_verified': True, 'paid_compute_allowed': False,
                              'runner_sha256': '4' * 64, 'source_sha': '5' * 40},
                  'assets': [{'role': 'weights', 'sha256': s.WEIGHT_SHA256, 'bytes': s.WEIGHT_BYTES},
                             {'role': 'config'}, {'role': 'normalization'}],
                  'resolved_config_sha256': sha(config_raw),
                  'policy': {'device': 'cpu', 'dtype': 'float32', 'batch_size': 1, 'sample_rate': 16000,
                             'window_samples': 320000, 'padding': 'right_zero_pad_to_20_seconds_no_crop_no_resample',
                             'prompt_token': '<na>', 'language_token': '<unk>', 'task_token': '<pr>',
                             'decode': 'full_vocab_argmax_merge_consecutive_remove_blank_only',
                             'head': 'final_ctc', 'retain_prefix_frames': True,
                             'max_model_initializations': 1, 'max_encoder_forwards': 9}}
        frozen_raw = (json.dumps(frozen) + '\n').encode()
        (self.root / 'frozen-run.json').write_bytes(frozen_raw)
        receipt['frozen_run_sha256'] = sha(frozen_raw)
        return {'inputs': inputs}, labels, receipt

    def run_fixture(self, inputs, labels, receipt):
        (self.root / 'returned.json').write_text(json.dumps(receipt))
        # Only replace the external private-file loader. Every native F32 file,
        # output SHA, CTC readback, and receipt counter is still checked.
        with patch.object(s, 'validate_input_files', return_value=(inputs, labels)):
            return s.score(self.root / 'unused-input.json', self.root / 'unused-private.json', self.root)

    def test_nine_constructed_returns_preserve_scope(self):
        private, public = self.run_fixture(*self.make_run())
        self.assertEqual(public['planned'], 9)
        self.assertEqual(public['passed'], 9)
        self.assertFalse(public['source_qualification'])
        self.assertFalse(public['training_authority'])
        self.assertFalse(public['promotion_allowed'])
        self.assertNotIn('rows', public)
        self.assertEqual(len(private['rows']), 9)

    def test_missing_receipt_never_shrinks_denominator(self):
        inputs, labels, receipt = self.make_run()
        receipt['rows'].pop()
        with self.assertRaisesRegex(s.EvidenceError, 'NINE_RECEIPT_ROWS_REQUIRED'):
            self.run_fixture(inputs, labels, receipt)

    def test_failed_top_level_receipt_cannot_pass_nine_controls(self):
        inputs, labels, receipt = self.make_run()
        receipt['status'] = 'FAILED'
        private, public = self.run_fixture(inputs, labels, receipt)
        self.assertEqual(public['complete_native_returns'], 9)
        self.assertEqual(public['passed'], 9)
        self.assertEqual(public['status'], 'FAILED_NATIVE_RUN')
        self.assertFalse(public['native_run_completed'])

    def test_unknown_top_level_status_rejected(self):
        inputs, labels, receipt = self.make_run()
        receipt['status'] = 'STARTED'
        with self.assertRaisesRegex(s.EvidenceError, 'RUN_RECEIPT_STATUS'):
            self.run_fixture(inputs, labels, receipt)

    def test_duplicate_row_identity_rejected(self):
        inputs, labels, receipt = self.make_run()
        receipt['rows'][-1] = copy.deepcopy(receipt['rows'][0])
        with self.assertRaisesRegex(s.EvidenceError, 'NINE_RECEIPT_ROWS_REQUIRED'):
            self.run_fixture(inputs, labels, receipt)

    def test_failed_and_not_started_retained_in_nine(self):
        inputs, labels, receipt = self.make_run()
        receipt['status'] = 'FAILED'
        receipt['rows'][-2].update({'status': 'FAILED', 'forward_returned': False})
        receipt['rows'][-1].update({'status': 'NOT_STARTED', 'forward_started': False, 'forward_returned': False})
        private, public = self.run_fixture(inputs, labels, receipt)
        self.assertEqual(public['planned'], 9)
        self.assertEqual(public['complete_native_returns'], 7)
        self.assertEqual(public['failed_or_unresolved'], 2)
        self.assertEqual(public['status'], 'INCOMPLETE_NATIVE_RETURNS')

    def test_changed_weight_identity_rejected(self):
        inputs, labels, receipt = self.make_run()
        receipt['weight_sha256'] = '0' * 64
        with self.assertRaisesRegex(s.EvidenceError, 'RUN_RECEIPT_MODEL_IDENTITY'):
            self.run_fixture(inputs, labels, receipt)

    def test_second_model_initialization_rejected(self):
        inputs, labels, receipt = self.make_run()
        receipt['model_initialization_attempts'] = 2
        with self.assertRaisesRegex(s.EvidenceError, 'INVALID_SINGLE_ATTEMPT_COUNTER'):
            self.run_fixture(inputs, labels, receipt)

    def test_missing_frozen_run_binding_rejected(self):
        inputs, labels, receipt = self.make_run()
        receipt.pop('frozen_run_sha256')
        with self.assertRaisesRegex(s.EvidenceError, 'FROZEN_RUN_REFERENCE_SHA'):
            self.run_fixture(inputs, labels, receipt)


class PublicErrorTests(unittest.TestCase):
    """Constructed exceptions only; no private file is accessed by these tests."""

    def test_exception_arguments_never_appear_in_public_output(self):
        secret = '/private/example-control/secret-label.wav'
        for error in (s.EvidenceError(secret), OSError(secret), KeyError(secret), ValueError(secret)):
            with self.subTest(error_type=type(error).__name__):
                projected = s.public_error(error)
                self.assertNotIn(secret, json.dumps(projected))
                self.assertEqual(projected['status'], 'EVIDENCE_REJECTED')
                self.assertFalse(projected['promotion_allowed'])


if __name__ == '__main__':
    unittest.main()
