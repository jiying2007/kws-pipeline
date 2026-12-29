"""Native pack/parser and decoder fixtures only. No PCM, model or NN calls."""
import ctypes as c
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.english_kws_v7.weak_phone.decoder import GreedyPhoneDecoder
from research.english_kws_v7.weak_phone import format as fmt

SOURCE = ROOT / 'research/english_kws_v7/weak_phone'
UNITS = ['_CTC_BLANK_', 'b', 'd', 'eɪ', 'f', 'h', 'i', 'k', 'l', 'm', 'n', 'oʊ', 'p', 's', 't', 'uː', 'v', 'w', 'z', 'æ', 'ɑ', 'ə', 'ɛ', 'ɹ', 'ʃ', 'ʌ']
VOCAB = bytes.fromhex('efea7dafa2393f2ec0b06eee371da02d832812378ea2f61d80ce48e909acc68b')
PROTOCOL = bytes.fromhex('12' * 32)
TARGETS = {1: [5, 3, 16, 11, 13, 21, 10], 2: [5, 3, 9, 22, 23, 11]}

class Run(c.Structure):
    _fields_ = [('token', c.c_uint32), ('first_frame', c.c_uint64), ('latest_frame', c.c_uint64),
                ('peak_margin', c.c_double), ('match_opportunity_consumed', c.c_uint32)]

class Decoder(c.Structure):
    _fields_ = [('magic', c.c_uint32), ('candidate_id', c.c_uint32), ('previous_argmax', c.c_uint32),
                ('has_previous', c.c_uint32), ('run_count', c.c_size_t), ('runs', Run * 7),
                ('segment_start', c.c_uint64), ('next_frame', c.c_uint64),
                ('last_available_sample', c.c_uint64), ('last_event_sample', c.c_uint64),
                ('events', c.c_uint64), ('suppressed', c.c_uint64),
                ('has_last_available', c.c_uint32), ('has_last_event', c.c_uint32)]

class Result(c.Structure):
    _fields_ = [('argmax', c.c_uint32), ('margin', c.c_double), ('emitted', c.c_uint32),
                ('cooldown_suppressed', c.c_uint32), ('candidate_id', c.c_uint32),
                ('available_after_sample', c.c_uint64), ('trigger_frame', c.c_uint64),
                ('first_target_phone_frame', c.c_uint64), ('span_frames', c.c_uint32),
                ('run_count', c.c_uint32), ('run_peak_margins', c.c_double * 7)]

def logits(token, margin=2.0, base=0.0):
    row = [base] * 26
    row[token] = base + margin
    return list(struct.unpack('<26f', struct.pack('<26f', *row)))

def fixture_pack(candidate=1):
    values = [0.0] * fmt.FLOAT_COUNT
    for i in range(40):
        values[fmt.PARAMETERS + i] = 1.0  # handwritten valid bank, no frontend run
        values[-40 + i] = 1.0
    return (fmt.HEADER.pack(fmt.MAGIC, 1, 160, candidate, *fmt.GEOMETRY, VOCAB, PROTOCOL)
            + struct.pack('<' + 'f' * fmt.FLOAT_COUNT, *values))

class WeakPhoneNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        library = Path(cls.tmp.name) / 'math.so'
        subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-pedantic',
                        '-ffp-contract=off', '-shared', '-fPIC', str(SOURCE / 'v7_weak_phone.c'),
                        '-lm', '-o', str(library)], check=True)
        cls.lib = c.CDLL(str(library))
        cls.lib.en_wp_decoder_bytes.restype = c.c_size_t
        cls.lib.en_wp_frame_result_bytes.restype = c.c_size_t
        cls.lib.en_wp_model_bytes.restype = c.c_size_t
        cls.lib.en_wp_decoder_init.argtypes = [c.POINTER(Decoder), c.c_uint32]
        cls.lib.en_wp_decoder_reset.argtypes = [c.POINTER(Decoder), c.c_uint64]
        cls.lib.en_wp_decoder_discontinuity.argtypes = [c.POINTER(Decoder), c.c_uint64]
        cls.lib.en_wp_decoder_accept.argtypes = [c.POINTER(Decoder), c.POINTER(c.c_float), c.c_uint64, c.c_uint64, c.POINTER(Result)]
        cls.lib.en_wp_model_load.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_uint32, c.c_void_p, c.c_void_p]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_nonfinite_runtime_checks_cannot_be_compiled_out(self):
        for flags in (('-ffinite-math-only',), ('-ffast-math',), ('-Ofast',)):
            with self.subTest(flags=flags):
                build = subprocess.run(
                    ['cc', '-std=c11', '-O2', *flags, '-fsyntax-only',
                     str(SOURCE / 'v7_weak_phone.c')], capture_output=True, text=True, check=False)
                self.assertNotEqual(build.returncode, 0)
                self.assertIn('Weak phone parity requires NaN/Inf checks', build.stderr)

    def test_public_layout_and_bound_vocabulary(self):
        self.assertEqual(c.sizeof(Decoder), self.lib.en_wp_decoder_bytes())
        self.assertEqual(c.sizeof(Result), self.lib.en_wp_frame_result_bytes())
        raw = json.dumps({'schema': 'kws-weak-phone-vocabulary-v1', 'blank_id': 0, 'units': UNITS},
                         ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode() + b'\n'
        import hashlib
        self.assertEqual(hashlib.sha256(raw).digest(), VOCAB)

    def load(self, raw, candidate=1, vocab=VOCAB, protocol=PROTOCOL):
        model = c.create_string_buffer(self.lib.en_wp_model_bytes())
        data = c.create_string_buffer(raw)
        return self.lib.en_wp_model_load(model, data, len(raw), candidate,
                                        c.create_string_buffer(vocab), c.create_string_buffer(protocol))

    def test_pack_accepts_only_bound_geometry_and_identity(self):
        raw = fixture_pack()
        self.assertEqual(len(raw), 225640)
        self.assertEqual(self.load(raw), 0)
        self.assertEqual(self.load(fixture_pack(2), 2), 0)
        for index in range(15):
            bad = bytearray(raw)
            value = struct.unpack_from('<I', bad, 8 + 4 * index)[0]
            struct.pack_into('<I', bad, 8 + 4 * index, value + 1)
            self.assertNotEqual(self.load(bytes(bad)), 0, index)
        for offset in (0, 68, 99, 100, 131, 132, 159):
            bad = bytearray(raw); bad[offset] ^= 1
            self.assertNotEqual(self.load(bytes(bad)), 0, offset)
        self.assertNotEqual(self.load(b'KWSV7C01' + raw[8:]), 0)
        self.assertNotEqual(self.load(raw[:-1]), 0)
        self.assertNotEqual(self.load(raw + b'\0'), 0)
        self.assertNotEqual(self.load(raw, 2), 0)
        self.assertNotEqual(self.load(raw, vocab=bytes(32)), 0)
        self.assertNotEqual(self.load(raw, protocol=bytes(32)), 0)

    def test_pack_rejects_nonfinite_and_bad_frontend(self):
        raw = fixture_pack()
        cases = [(0, float('nan')), (100, float('inf')), (fmt.PARAMETERS, -0.1),
                 (fmt.PARAMETERS, 1.1), (fmt.PARAMETERS, 0.0),
                 (fmt.FLOAT_COUNT - 80, float('-inf')), (fmt.FLOAT_COUNT - 1, 0.0)]
        for index, value in cases:
            bad = bytearray(raw); struct.pack_into('<f', bad, 160 + 4 * index, value)
            self.assertNotEqual(self.load(bytes(bad)), 0, (index, value))

    def compare(self, candidate, rows, origin=0):
        native, reference = Decoder(), GreedyPhoneDecoder(candidate, UNITS)
        self.assertEqual(self.lib.en_wp_decoder_init(c.byref(native), candidate), 0)
        if origin:
            self.assertEqual(self.lib.en_wp_decoder_reset(c.byref(native), origin), 0)
            reference.reset(origin)
        events = []
        for frame, row in enumerate(rows):
            # All comparison inputs are hand-constructed IEEE754 float32 logits.
            row = list(struct.unpack('<26f', struct.pack('<26f', *row)))
            result = Result()
            available = origin + 512 + 160 * frame
            self.assertEqual(self.lib.en_wp_decoder_accept(c.byref(native), (c.c_float * 26)(*row), frame, available, c.byref(result)), 0)
            expected = reference.accept(row, frame, available)
            self.assertEqual(result.argmax, expected['argmax'])
            self.assertEqual(result.margin, expected['margin'])
            self.assertEqual(bool(result.cooldown_suppressed), expected['cooldown_suppressed'])
            self.assertEqual(bool(result.emitted), expected['event'] is not None)
            if result.emitted:
                actual = {key: getattr(result, key) for key in ('candidate_id', 'available_after_sample', 'trigger_frame', 'first_target_phone_frame', 'span_frames')}
                actual['run_peak_margins'] = list(result.run_peak_margins[:result.run_count])
                self.assertEqual(actual, expected['event']); events.append(actual)
        self.assertEqual(native.events, reference.events)
        self.assertEqual(native.suppressed, reference.suppressed)
        return events, native

    def test_ordered_targets_blank_and_repeats(self):
        for candidate, target in TARGETS.items():
            events, _ = self.compare(candidate, [logits(x, 1.0) for x in target])
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['span_frames'], len(target))
            rows = [row for x in target for row in (logits(x), logits(x), logits(0))]
            self.assertEqual(len(self.compare(candidate, rows)[0]), 1)
            rows = [logits(x) for x in target[:2]] + [logits(0), logits(target[1])] + [logits(x) for x in target[2:]]
            self.assertEqual(self.compare(candidate, rows)[0], [])

    def test_uniform_constant_and_low_margin_intrusions(self):
        for candidate, target in TARGETS.items():
            self.assertEqual(self.compare(candidate, [[0.0] * 26] * 300)[0], [])
            self.assertEqual(self.compare(candidate, [logits(target[0])] * 300)[0], [])
            rows = [logits(x) for x in target[:2]] + [logits(1, 0.2)] + [logits(x) for x in target[2:]]
            self.assertEqual(self.compare(candidate, rows)[0], [])
            rows = [logits(x) for x in target[:-1]] + [logits(target[-1], 1.0 - 2**-20), logits(target[-1], 1.0)]
            events, _ = self.compare(candidate, rows)
            self.assertEqual([x['trigger_frame'] for x in events], [len(target)])

    def test_double_margin_boundary_and_ties(self):
        for candidate, target in TARGETS.items():
            row = [2**-25] * 26; row[target[-1]] = 1.0
            rows = [logits(x) for x in target[:-1]] + [row, logits(target[-1], 1.0)]
            self.assertEqual([x['trigger_frame'] for x in self.compare(candidate, rows)[0]], [len(target)])
        row = [0.0] * 26; row[1] = row[5] = 2.0
        _, state = self.compare(2, [row])
        self.assertEqual(state.previous_argmax, 1)

    def test_span_boundary_and_expired_long_run(self):
        for candidate, target in TARGETS.items():
            for span in (160, 161):
                rows = [logits(target[0])] + [logits(0)] * (span - len(target)) + [logits(x) for x in target[1:]]
                self.assertEqual(len(self.compare(candidate, rows)[0]), int(span == 160))
            rows = [logits(target[0])] * 170 + [logits(x) for x in target[1:]]
            self.assertEqual(self.compare(candidate, rows)[0], [])

    def test_cooldown_consumes_suppressed_terminal_run(self):
        target = TARGETS[2]
        rows = [logits(x) for x in target] + [logits(0)] + [logits(x) for x in target]
        rows += [logits(target[-1])] * 110 + [logits(0)] + [logits(x) for x in target]
        events, state = self.compare(2, rows)
        self.assertEqual(len(events), 2)
        self.assertEqual(state.suppressed, 1)
        self.assertGreater(events[1]['trigger_frame'], 120)

    def test_bad_input_atomicity_and_explicit_discontinuity(self):
        d = Decoder(); self.assertEqual(self.lib.en_wp_decoder_init(c.byref(d), 2), 0)
        result = Result(); result.argmax = 123
        good = (c.c_float * 26)(*logits(5))
        before, out = bytes(d), bytes(result)
        for frame, clock, row in [(1, 512, good), (0, 513, good), (0, 512, (c.c_float * 26)(*[float('nan')] * 26))]:
            self.assertNotEqual(self.lib.en_wp_decoder_accept(c.byref(d), row, frame, clock, c.byref(result)), 0)
            self.assertEqual(bytes(d), before); self.assertEqual(bytes(result), out)
        self.assertEqual(self.lib.en_wp_decoder_accept(c.byref(d), good, 0, 512, c.byref(result)), 0)
        self.assertNotEqual(self.lib.en_wp_decoder_discontinuity(c.byref(d), 512), 0)
        self.assertEqual(self.lib.en_wp_decoder_discontinuity(c.byref(d), 2000), 0)
        self.assertEqual(d.run_count, 0); self.assertEqual(d.has_previous, 0); self.assertEqual(d.events, 0)
        self.assertEqual(self.lib.en_wp_decoder_accept(c.byref(d), good, 0, 2512, c.byref(result)), 0)
        self.assertEqual(len(self.compare(2, [logits(x) for x in TARGETS[2]], origin=5000)[0]), 1)
        self.assertEqual(self.lib.en_wp_decoder_reset(c.byref(d), 2**64 - 512), 0)
        self.assertNotEqual(self.lib.en_wp_decoder_accept(c.byref(d), good, 0, 0, c.byref(result)), 0)

if __name__ == '__main__':
    unittest.main()
