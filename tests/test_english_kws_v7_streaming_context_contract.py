"""Source/metadata/constructed-array contracts. No real model or audio calls."""
from __future__ import annotations
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from research.english_kws_v7.learning_rate import protocol as w4
from research.english_kws_v7.weak_phone import format as codec
from research.english_kws_v7.streaming_context import operations as op, protocol as p, train


def digest_fixture(shapes):
    return {'identity': 'named-sorted-f32-arrays-shape-header-and-raw-sha256-v1', 'sha256': 'a' * 64,
            'arrays': [{'name': k, 'shape': list(shapes[k]), 'dtype': 'little-endian-float32',
                        'bytes': 4 * math.prod(shapes[k]), 'sha256': 'b' * 64} for k in sorted(shapes)]}


def trace_fixture(contrast, candidate='MERO'):
    sources = {f's{i}': [{'row_id': f'r{i}-{j:02}', 'pcm_samples': 5312 + 160 * j,
                         'target_ids': [5, 3]} for j in range(12)] for i in range(8)}
    rows = []
    for step in range(1, 2049):
        source = sorted(sources)[(step - 1) % 8]
        row = sources[source][((step - 1) // 8) % 12]
        frames = 1 + (row['pcm_samples'] - 512) // 160
        request, noise, prefix = .4, .2, .3
        total, base, contribution = op.objective(request, noise, prefix, contrast)
        sha = hashlib.sha256(str(step).encode()).hexdigest()
        rows.append({'step': step, 'row_id': row['row_id'], 'source_id': source,
                     'original_speech_frames': frames, 'total_speech_frames': frames + 100, 'target_units': 2,
                     'loss': total, 'base_loss': base, 'request_ctc_per_original_frame': request,
                     'procedural_noise_blank': noise, 'known_prefix_blank': prefix,
                     'weighted_prefix_contribution': contribution, 'learning_rate': .0012,
                     'noise_seed': p.DEFAULTS['training']['procedural_noise']['seed_bases'][candidate] + step,
                     'augmented_original_pcm_sha256': sha, 'prefixed_pcm_sha256': sha, 'procedural_noise_pcm_sha256': sha})
    trace = {'schema': 'kws-streaming-context-training-trace-v1', 'arm': p.ARMS[contrast], 'contrast': contrast,
             'candidate': candidate, 'training_protocol_sha256': 'c' * 64, 'selected_step': 2048,
             'speech_evidence_status': 'UNKNOWN', 'speech_binary_negative_labels': 0,
             'ctc_exclusive_phone_gradients_and_latent_blank_alignment_disclosed': True,
             'reporting': deepcopy(p.DEFAULTS['reporting']), 'counts': op.expected_complete_counts(contrast), 'rows': rows}
    initial = {'schema': 'kws-streaming-context-initialization-v1', 'arm': p.ARMS[contrast], 'contrast': contrast,
               'candidate': candidate, 'seed': p.DEFAULTS['training']['seeds'][candidate],
               'training_protocol_sha256': 'c' * 64, 'model_initialization_ordinal': 1,
               'optimizer_updates_before_capture': 0, 'normalization_scope': 'all_original_unpadded_TRAIN96_frames_only',
               'additional_model_initializations_or_forwards': 0,
               'initial_state': digest_fixture(dict(codec.STATE_LAYOUT)),
               'normalization': digest_fixture({'mel_filters': (257, 40), 'train_mean': (40,), 'train_scale': (40,)})}
    return trace, initial, sources


class ProtocolContracts(unittest.TestCase):
    def test_closed_w4_defaults_unchanged_and_new_caps(self):
        self.assertEqual(w4.DEFAULTS['training']['max_fits'], 2)
        self.assertEqual(w4.DEFAULTS['training']['export_torch_forwards'], 96)
        self.assertEqual(p.DEFAULTS['training']['optimizer'], w4.DEFAULTS['training']['optimizer'])
        self.assertEqual(p.DEFAULTS['training']['max_fits'], 4)
        self.assertEqual(p.DEFAULTS['training']['export_torch_forwards'], 192)
        self.assertEqual(p.DEFAULTS['training']['export_native_forwards'], 192)
        self.assertEqual(p.DEFAULTS['input_geometry'], w4.DEFAULTS['input_geometry'])
        self.assertFalse(p.DEFAULTS['contrast_pack_binding']['same_candidate_W7_W8_distinguished_by_header_alone'])

    def test_fixed_weights_views_and_lr(self):
        self.assertEqual([p.prefix_blank_weight(c) for c in p.ARMS], [0.0, .35])
        self.assertEqual(p.VIEWS, ('whole_original', '16000_zero_prefix_plus_whole_original'))
        optimizer = types.SimpleNamespace(param_groups=[{'lr': 99.0}])
        for arm in p.ARMS:
            for step in (1, 1536, 1537, 2048):
                self.assertEqual(train.set_learning_rate(optimizer, arm, step), .0012)
        for step in (0, 2049):
            with self.assertRaises(ValueError):
                train.set_learning_rate(optimizer, 'W7', step)

    def test_prefix_preserves_whole_content_and_frame_geometry(self):
        raw = struct.pack('<' + 'h' * 1001, *[(i % 51) - 25 for i in range(1001)])
        self.assertIs(op.view_pcm(p.VIEWS[0], raw), raw)
        prefixed = op.view_pcm(p.VIEWS[1], raw)
        self.assertEqual(prefixed[:32000], bytes(32000))
        self.assertEqual(prefixed[32000:], raw)
        self.assertEqual(1 + (len(prefixed) // 2 - 512) // 160, 100 + 1 + (len(raw) // 2 - 512) // 160)
        for invalid in (b'x', bytes(1662), bytes(2 * 240001)):
            with self.assertRaises(ValueError):
                op.prefixed_pcm(invalid)
        with self.assertRaises(ValueError):
            op.view_pcm('invented', raw)

    def test_objective_prefix_only_difference(self):
        w7, base, zero = op.objective(2.0, 4.0, 8.0, 'W7')
        w8, base8, added = op.objective(2.0, 4.0, 8.0, 'W8')
        self.assertEqual(base, base8)
        self.assertEqual(zero, 0.0)
        self.assertAlmostEqual(w7, 1.7)
        self.assertAlmostEqual(added, .175 * 8.0)
        self.assertAlmostEqual(w8 - w7, 1.4)

    def test_prefix97_is_silent_effective_window_98_is_mixed(self):
        self.assertLess(97 * 160 + 455, 16000)
        self.assertGreaterEqual(98 * 160 + 455, 16000)
        self.assertEqual(p.PURE_PREFIX_FRAME_STOP, 98)
        self.assertEqual(p.DEFAULTS['training']['loss']['mixed_boundary_frames_never_blank_supervised'], [98, 99])

    def test_initialization_digest_binds_bytes_names_shapes_and_order(self):
        class Array:
            dtype = 'f32'
            def __init__(self, values, shape):
                self.shape = shape
                self.raw = struct.pack('<' + str(len(values)) + 'f', *values)
            def astype(self, dtype, copy):
                self.requested_dtype = dtype
                return self
            def tobytes(self, order):
                return self.raw
        fake_np = types.SimpleNamespace(float32='f32', asarray=lambda x: x,
            isfinite=lambda x: types.SimpleNamespace(all=lambda: all(math.isfinite(v) for v in struct.unpack('<' + str(len(x.raw) // 4) + 'f', x.raw))))
        a, b = Array([1.0, 2.0], (2,)), Array([3.0], (1,))
        first = op.array_digest({'b': b, 'a': a}, fake_np)
        self.assertEqual(first, op.array_digest({'a': a, 'b': b}, fake_np))
        self.assertNotEqual(first['sha256'], op.array_digest({'a': Array([1.0, 2.1], (2,)), 'b': b}, fake_np)['sha256'])
        self.assertNotEqual(first['sha256'], op.array_digest({'a': Array([1.0, 2.0], (1, 2)), 'b': b}, fake_np)['sha256'])
        with self.assertRaises(ValueError):
            op.array_digest({'a': Array([float('nan')], (1,))}, fake_np)


class LossAndCountContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.counts = op.Counts(Path(self.temp.name) / 'journal')
        self.addCleanup(self.counts.close)

    def test_new192_export_guard_does_not_call_any_real_network(self):
        fake = mock.Mock(side_effect=lambda value: value)
        for i in range(192):
            self.counts.forward('export_parity', fake, i, str(i), p.VIEWS[i // 96])
        self.assertEqual(fake.call_count, 192)
        with self.assertRaises(ValueError):
            self.counts.forward('export_parity', fake, 192)
        self.assertEqual(fake.call_count, 192)
        with self.assertRaises(ValueError):
            self.counts.forward('noisy_native_request', fake, 0)

    def test_one_init_cap_with_mock_constructor(self):
        with mock.patch.object(op.acoustic, 'build_model', return_value=object()) as constructor:
            self.counts.initialize(object())
            with self.assertRaises(ValueError):
                self.counts.initialize(object())
        self.assertEqual(constructor.call_count, 1)

    def test_content_ctc_and_known_prefix_use_disjoint_correct_slices(self):
        slices = []
        class Tensor:
            ndim = 3
            def __init__(self, frames): self.shape = (1, frames, 26)
            def __getitem__(self, key):
                slices.append(key)
                sl = key[1]
                start, stop, _ = sl.indices(self.shape[1])
                return Tensor(stop - start)
        class LogProb:
            def __getitem__(self, key):
                self.key = key
                return self
            def mean(self): return -.7
        seen = []
        fake_torch = types.SimpleNamespace(nn=types.SimpleNamespace(functional=types.SimpleNamespace(
            log_softmax=lambda values, dim: seen.append((values.shape, dim)) or LogProb())), isfinite=math.isfinite)
        with mock.patch.object(op.acoustic, 'request_ctc_loss', return_value=1.25) as ctc:
            request, prefix = self.counts.losses(Tensor(132), 32, [5, 3], fake_torch)
        self.assertEqual(ctc.call_args.args[0].shape, (1, 32, 26))
        self.assertEqual(slices[0][1], slice(100, None, None))
        self.assertEqual(slices[1][1], slice(None, 98, None))
        self.assertEqual(seen, [((1, 98, 26), -1)])
        self.assertEqual((request, prefix), (1.25, .7))
        self.assertEqual(self.counts.values['content_ctc_calls_returned'], 1)
        self.assertEqual(self.counts.values['prefix_blank_math_returned'], 1)
        with self.assertRaises(ValueError):
            op.known_prefix_blank_loss(Tensor(132), 32, 'unknown_speech', fake_torch)
        with self.assertRaises(ValueError):
            self.counts.losses(Tensor(131), 32, [5, 3], fake_torch)

    def test_expected_complete_counts_distinguish_prefix_objective(self):
        a, b = op.expected_complete_counts('W7'), op.expected_complete_counts('W8')
        self.assertEqual(a['forwards_returned'], {'prefixed_noisy_native_request': 2048, 'procedural_non_speech': 2048, 'export_parity': 192})
        self.assertEqual(a['native_forwards_returned'], 192)
        self.assertEqual((a['prefix_blank_math_returned'], b['prefix_blank_math_returned']), (2048, 2048))
        self.assertEqual((a.pop('prefix_blank_objective_updates'), b.pop('prefix_blank_objective_updates')), (0, 2048))
        self.assertEqual(a, b)


class PairingContracts(unittest.TestCase):
    def setUp(self):
        self.w7, self.i7, self.sources = trace_fixture('W7')
        self.w8, self.i8, _ = trace_fixture('W8')

    def compare(self):
        return train.compare_paired_traces(self.w7, self.w8, self.i7, self.i8, 'MERO', 'c' * 64, self.sources)

    def test_all2048_input_and_initial_state_pair(self):
        result = self.compare()
        self.assertTrue(result['paired_implementation_passed'])
        self.assertEqual(result['records_verified_per_trace'], 2048)

    def test_changed_input_is_not_hidden_by_equal_scalar_loss(self):
        self.w8['rows'][177]['prefixed_pcm_sha256'] = 'd' * 64
        result = self.compare()
        self.assertFalse(result['paired_implementation_passed'])
        self.assertEqual(result['input_identity_differences'], [{'step': 178, 'differing_fields': ['prefixed_pcm_sha256']}])

    def test_changed_initialization_or_normalization_rejects_pair(self):
        self.i8['initial_state']['sha256'] = 'd' * 64
        self.assertFalse(self.compare()['actual_initial_state_exact'])
        self.i8['initial_state'] = deepcopy(self.i7['initial_state'])
        self.i8['normalization']['sha256'] = 'e' * 64
        self.assertFalse(self.compare()['original_unpadded_normalization_exact'])

    def test_later_loss_difference_expected_but_first_components_must_match(self):
        def change(step):
            value = self.w8['rows'][step]
            value['request_ctc_per_original_frame'] += .2
            total, base, added = op.objective(value['request_ctc_per_original_frame'], value['procedural_noise_blank'], value['known_prefix_blank'], 'W8')
            value.update(loss=total, base_loss=base, weighted_prefix_contribution=added)
        change(9)
        self.assertTrue(self.compare()['paired_implementation_passed'])
        change(0)
        self.assertFalse(self.compare()['first_step_shared_loss_components_exact'])

    def test_full_trace_count_and_loss_formula_required(self):
        self.w8['rows'].pop()
        with self.assertRaises(ValueError): self.compare()
        self.w8, self.i8, _ = trace_fixture('W8')
        self.w8['rows'][42]['weighted_prefix_contribution'] = 0.0
        with self.assertRaises(ValueError): self.compare()

    def test_wrong_normalization_geometry_rejected_without_weights(self):
        self.i8['normalization']['arrays'][0]['shape'] = [40]
        with self.assertRaises(ValueError): self.compare()


class FirstReturnContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.counts = op.Counts(self.root / 'journal')
        self.addCleanup(self.counts.close)

    def test_failed_spawn_consumes_one_attempt_and_keeps_receipt(self):
        folder = self.root / 'row'; folder.mkdir()
        with mock.patch.object(op.subprocess, 'Popen', side_effect=OSError('mock only')) as popen:
            with self.assertRaises(OSError):
                op.native_first_return(['mock'], folder, self.counts, op.time.monotonic() + 10, 'r', p.VIEWS[0])
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(self.counts.values['native_forwards_started'], 1)
        self.assertEqual(self.counts.values['native_forwards_returned'], 0)
        self.assertTrue((folder / 'PROCESS_RETURNED.json').is_file())

    def test_timeout_preserves_raw_before_failure_and_does_not_retry(self):
        folder = self.root / 'row'; folder.mkdir()
        (folder / 'logits.f32').write_bytes(b'constructed partial')
        proc = mock.Mock()
        proc.wait.side_effect = [op.subprocess.TimeoutExpired('mock', 1), -9]
        proc.poll.return_value = -9
        with mock.patch.object(op.subprocess, 'Popen', return_value=proc) as popen:
            with self.assertRaises(ValueError):
                op.native_first_return(['mock'], folder, self.counts, op.time.monotonic() + 10, 'r', p.VIEWS[1])
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(proc.kill.call_count, 1)
        receipt = json.loads((folder / 'PROCESS_RETURNED.json').read_text())
        self.assertEqual(receipt['status'], 'TIMED_OUT')
        self.assertEqual(self.counts.values['native_forwards_returned'], 1)
        self.assertTrue(any(Path(x['path']).name == 'logits.f32' for x in receipt['outputs']))

    def test_192_native_cap_precedes_spawn(self):
        folder = self.root / 'row'; folder.mkdir()
        self.counts.values['native_forwards_started'] = 192
        with mock.patch.object(op.subprocess, 'Popen') as popen:
            with self.assertRaises(ValueError):
                op.native_first_return(['mock'], folder, self.counts, op.time.monotonic() + 10, 'r', p.VIEWS[0])
        popen.assert_not_called()

    def test_export_failure_retains_all192_slots_without_further_forward(self):
        output = self.root / 'model'; output.mkdir()
        rows = [{'row_id': f'r{i:02}', 'source_id': f's{i // 12}', 'pcm_samples': 832,
                 'pcm_sha256': hashlib.sha256(bytes(1664)).hexdigest()} for i in range(96)]
        pcms = {r['row_id']: bytes(1664) for r in rows}
        network = types.SimpleNamespace(eval=mock.Mock())
        torch = types.SimpleNamespace(no_grad=nullcontext)
        with mock.patch.object(op.acoustic, 'extract_features', side_effect=ValueError('constructed failure')) as extract:
            result = op.native_parity({}, 'c' * 64, 'W7', 'MERO', network, None, None, None, rows, pcms,
                                      self.root / 'pack', output, self.counts, torch, None, op.time.monotonic() + 10, [])
        self.assertEqual(extract.call_count, 1)
        self.assertEqual(len(result['rows']), 192)
        self.assertFalse(result['allclose'])
        self.assertEqual(sum(r['status'] == 'NOT_RUN_AFTER_FIRST_EXPORT_FAILURE' for r in result['rows']), 191)
        self.assertEqual(self.counts.values['forwards_started']['export_parity'], 0)
        self.assertEqual(self.counts.values['native_forwards_started'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
