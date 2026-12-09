"""Pure-logit mathematical checks; no audio, model or saved acoustic output."""
import copy
import ctypes as ct
import itertools
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/english_kws_v7/path_mean"
sys.path.insert(0, str(SOURCE))
import v7_ctc_path_mean as reference


def point(threshold, maximum=32, cooldown=0, minimum=3, margin=0.0):
    return dict(decoder=reference.DECODER, min_window_frames=minimum, max_window_frames=maximum,
                cooldown_samples=cooldown, score_threshold=threshold, min_complete_margin=margin)


def collapse(path):
    # Collapse adjacent repeats first, then remove blank. No forward DP used.
    return tuple(token for i, token in enumerate(path)
                 if token != 0 and (i == 0 or token != path[i - 1]))


def enumerate_path_weights(rows):
    full, partial = [], []
    for path in itertools.product(range(4), repeat=len(rows)):
        labels = collapse(path)
        if labels not in ((), (1,), (1, 2), (1, 2, 3)):
            continue
        weight = math.exp(math.fsum(row[token] - row[0] for row, token in zip(rows, path)))
        (full if labels == (1, 2, 3) else partial).append(weight)
    return full, partial


class Parameters(ct.Structure):
    _fields_ = [("min_window_frames", ct.c_uint32), ("max_window_frames", ct.c_uint32),
                ("cooldown_samples", ct.c_uint64), ("score_threshold", ct.c_double),
                ("min_complete_margin", ct.c_double)]

    @classmethod
    def from_point(cls, p):
        return cls(*(p[name] for name, _ in cls._fields_))


class Event(ct.Structure):
    _fields_ = [("detected", ct.c_uint32), ("keyword_id", ct.c_uint32),
                ("available_after_sample", ct.c_uint64), ("score_available", ct.c_uint32),
                ("window_frames", ct.c_uint32), ("window_first_frame_sample", ct.c_uint64),
                ("score", ct.c_double), ("complete_margin", ct.c_double)]


class State(ct.Structure):
    _fields_ = [("magic", ct.c_uint32), ("keyword_id", ct.c_uint32),
                ("clock_initialized", ct.c_uint32), ("after_discontinuity", ct.c_uint32),
                ("window_count", ct.c_uint32), ("parameters", Parameters),
                ("last_sample", ct.c_uint64), ("cooldown_until", ct.c_uint64),
                ("event_count", ct.c_uint64), ("paths", (ct.c_double * 7) * reference.MAX_WINDOW)]


ORDERED = [(0.0, 8.0, -8.0, -8.0), (0.0, -8.0, 8.0, -8.0), (0.0, -8.0, -8.0, 8.0)]


class PathMeanMathematics(unittest.TestCase):
    def test_counts_match_independent_short_path_enumeration(self):
        for n in range(9):
            full, partial = enumerate_path_weights([(0.0,) * 4] * n)
            self.assertEqual(reference.path_counts(n), (len(full), len(partial)))

    def test_explicit_positive_working_point_and_new_identity_are_required(self):
        p = point(1e-6)
        reference.point_parameters(p)
        for change in [dict(decoder="ctc-sequence-score-v1"), dict(decoder="ctc-greedy-v1"),
                       dict(score_threshold=0), dict(score_threshold=-1e-6),
                       dict(score_threshold=float("inf")), dict(score_threshold=float("nan")),
                       dict(score_threshold=True), dict(score_threshold=10 ** 1000),
                       dict(min_complete_margin=-1e-6), dict(min_complete_margin=True),
                       dict(min_window_frames=2), dict(max_window_frames=257),
                       dict(cooldown_samples=-1), dict(cooldown_samples=reference.UINT64_MAX // 2 + 1)]:
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                reference.point_parameters(dict(p, **change))
        for absent in reference.FIELDS:
            incomplete = dict(p)
            del incomplete[absent]
            with self.assertRaises(ValueError):
                reference.Decoder(incomplete)
        for schema in (None, "english-kws-v7-frozen-working-point-v2"):
            with self.assertRaises(ValueError):
                reference.parameters_from_working_point(dict(p, schema=schema))
        self.assertEqual(reference.parameters_from_working_point(dict(p, schema=reference.POINT_SCHEMA)), p)
        for bad in (-1, 257, 3.0, True):
            with self.assertRaises(ValueError):
                reference.path_counts(bad)


class NativePathMean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="kws-path-mean-math-")
        cls.addClassCleanup(cls.temp.cleanup)
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if not compiler:
            raise unittest.SkipTest("C11 compiler unavailable")
        library = Path(cls.temp.name) / "path-mean.so"
        # Deliberately compile only this mathematical decoder, no model/front-end.
        subprocess.run([compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-pedantic",
                        "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC",
                        str(SOURCE / "v7_ctc_path_mean.c"), "-lm", "-o", str(library)],
                       check=True, capture_output=True, text=True)
        cls.native = ct.CDLL(str(library))
        n = cls.native
        n.en_v7_ctc_path_mean_state_bytes.restype = ct.c_size_t
        n.en_v7_ctc_path_mean_counts.argtypes = [ct.c_uint32, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
        n.en_v7_ctc_path_mean_validate.argtypes = [ct.c_char_p, ct.POINTER(Parameters)]
        n.en_v7_ctc_path_mean_init.argtypes = [ct.POINTER(State), ct.c_char_p, ct.c_uint32, ct.POINTER(Parameters)]
        n.en_v7_ctc_path_mean_reset.argtypes = [ct.POINTER(State)]
        n.en_v7_ctc_path_mean_discontinuity.argtypes = [ct.POINTER(State), ct.c_uint64]
        n.en_v7_ctc_path_mean_accept.argtypes = [ct.POINTER(State), ct.POINTER(ct.c_float), ct.c_uint64, ct.POINTER(Event)]

    def new_pair(self, p, keyword=1):
        state = State()
        self.assertEqual(ct.sizeof(state), self.native.en_v7_ctc_path_mean_state_bytes())
        self.assertEqual(self.native.en_v7_ctc_path_mean_init(ct.byref(state), reference.DECODER.encode(), keyword,
                         ct.byref(Parameters.from_point(p))), 0)
        return reference.Decoder(p, keyword), state

    def push_pair(self, py, state, row, clock):
        event = Event()
        status = self.native.en_v7_ctc_path_mean_accept(ct.byref(state), (ct.c_float * 4)(*row), clock, ct.byref(event))
        self.assertEqual(status, 0)
        expected = py.push(row, clock)
        actual = {name: getattr(event, name) for name, _ in Event._fields_}
        for name in actual:
            if name in ("score", "complete_margin"):
                self.assertAlmostEqual(actual[name], expected[name], delta=2e-12)
            else:
                self.assertEqual(actual[name], expected[name], name)
        self.assertEqual(state.window_count, len(py.windows))
        self.assertEqual(state.event_count, py.event_count)
        self.assertEqual(state.cooldown_until, py.next_allowed)
        return actual

    def test_uint64_counts_exact_for_every_supported_window(self):
        for n in range(reference.MAX_WINDOW + 1):
            full, partial = ct.c_uint64(), ct.c_uint64()
            self.assertEqual(self.native.en_v7_ctc_path_mean_counts(n, ct.byref(full), ct.byref(partial)), 0)
            self.assertEqual((full.value, partial.value), reference.path_counts(n))
        self.assertEqual(full.value, math.comb(259, 6))
        self.assertLess(full.value * 259, reference.UINT64_MAX)
        full, partial = ct.c_uint64(111), ct.c_uint64(222)
        self.assertEqual(self.native.en_v7_ctc_path_mean_counts(257, ct.byref(full), ct.byref(partial)), -1)
        self.assertEqual((full.value, partial.value), (111, 222))
        self.assertEqual(self.native.en_v7_ctc_path_mean_counts(3, None, ct.byref(partial)), -1)
        self.assertEqual(partial.value, 222)

    def test_weighted_means_match_independent_enumerated_paths(self):
        for length in (3, 4, 5, 6):
            rows = [(0.0, 4.0, -3.0, -3.0)] * (length - 2) + [(0.0, -3.0, 4.0, -3.0), (0.0, -3.0, -3.0, 4.0)]
            full, partial = enumerate_path_weights(rows)
            # Direct arithmetic means of independent enumerated path weights.
            expected_full_mean = math.log(math.fsum(full) / len(full))
            expected_partial_mean = math.log(math.fsum(partial) / len(partial))
            expected_score = expected_full_mean / length
            expected_margin = expected_full_mean - expected_partial_mean
            self.assertGreater(expected_margin, 0)
            py, state = self.new_pair(point(1e6, maximum=length, minimum=length))
            for i, row in enumerate(rows):
                event = self.push_pair(py, state, row, 512 + i * reference.HOP)
            self.assertEqual(event["score_available"], 1)
            self.assertEqual(event["window_frames"], length)
            self.assertAlmostEqual(event["score"], expected_score, places=12)
            self.assertAlmostEqual(event["complete_margin"], expected_margin, places=12)
            self.assertEqual(event["detected"], 0)

    def test_uniform_and_blank_dominant_logits_never_trigger_positive_point(self):
        for row in [(0.0, 0.0, 0.0, 0.0), (5.0, 0.0, 0.0, 0.0), (2.0, 1.0, -1.0, 0.0)]:
            py, state = self.new_pair(point(1e-6, maximum=256))
            for i in range(300):
                event = self.push_pair(py, state, row, 512 + i * reference.HOP)
                self.assertEqual(event["detected"], 0)
                if event["score_available"]:
                    self.assertLess(event["score"], 1e-6)
            self.assertEqual(state.window_count, 256)
            self.assertEqual(state.event_count, 0)

    def test_ordered_tokens_trigger_and_clear_all_paths(self):
        py, state = self.new_pair(point(1e-6, maximum=8), keyword=2)
        events = [self.push_pair(py, state, row, 512 + i * reference.HOP) for i, row in enumerate(ORDERED)]
        self.assertEqual([event["detected"] for event in events], [0, 0, 1])
        self.assertEqual(events[-1]["keyword_id"], 2)
        self.assertEqual(events[-1]["window_first_frame_sample"], 512)
        self.assertEqual(events[-1]["available_after_sample"], 832)
        self.assertEqual(state.window_count, 0)
        self.assertEqual(py.windows, [])
        self.assertEqual(state.event_count, 1)
        self.assertEqual(self.push_pair(py, state, ORDERED[2], 992)["detected"], 0)

    def test_common_per_frame_additive_constant_does_not_change_scores_or_events(self):
        rng = random.Random(177)
        rows = [tuple(rng.randint(-12, 12) * 0.5 for _ in range(4)) for _ in range(150)]
        rows[20:23] = ORDERED
        p = point(1.3, maximum=16, cooldown=640, margin=0.1)
        left_py, left_c = self.new_pair(p)
        right_py, right_c = self.new_pair(p)
        for i, row in enumerate(rows):
            shift = (i % 7 - 3) * 8.0  # Exactly representable before/after float32 conversion.
            a = self.push_pair(left_py, left_c, row, 512 + i * reference.HOP)
            b = self.push_pair(right_py, right_c, tuple(x + shift for x in row), 512 + i * reference.HOP)
            self.assertEqual(a, b)

    def test_cooldown_frames_cannot_seed_later_event(self):
        py, state = self.new_pair(point(1e-6, maximum=3, cooldown=640))
        rows = ORDERED + ORDERED + [ORDERED[2]] + ORDERED
        events = [self.push_pair(py, state, row, 512 + i * reference.HOP) for i, row in enumerate(rows)]
        self.assertEqual([i for i, event in enumerate(events) if event["detected"]], [2, 9])
        for event in events[3:6]:
            self.assertEqual(event["score_available"], 0)
            self.assertEqual(event["window_frames"], 0)
        self.assertEqual(events[6]["detected"], 0)

    def test_discontinuity_drops_prefix_and_reset_preserves_event_count(self):
        py, state = self.new_pair(point(1e-6, maximum=3, cooldown=640))
        self.push_pair(py, state, ORDERED[0], 512)
        self.push_pair(py, state, ORDERED[1], 672)
        self.assertEqual(self.native.en_v7_ctc_path_mean_discontinuity(ct.byref(state), 1000), 0)
        py.discontinuity(1000)
        self.assertEqual(self.push_pair(py, state, ORDERED[2], 1512)["detected"], 0)
        for i, row in enumerate(ORDERED):
            event = self.push_pair(py, state, row, 1672 + i * 160)
        self.assertEqual(event["detected"], 1)
        self.assertEqual(self.native.en_v7_ctc_path_mean_reset(ct.byref(state)), 0)
        py.reset()
        self.assertEqual(state.event_count, 1)
        self.assertEqual(state.window_count, 0)
        for i, row in enumerate(ORDERED):
            event = self.push_pair(py, state, row, 512 + i * 160)
        self.assertEqual(event["detected"], 1)
        self.assertEqual(state.event_count, 2)

    def test_invalid_inputs_leave_python_and_c_state_and_c_output_unchanged(self):
        py, state = self.new_pair(point(1e-6, maximum=8))
        self.push_pair(py, state, ORDERED[0], 512)
        self.push_pair(py, state, ORDERED[1], 672)
        original_py, original_c = copy.deepcopy(py.__dict__), bytes(state)
        for row, clock in [(ORDERED[2], 672), (ORDERED[2], 671), (ORDERED[2], 831),
                           (ORDERED[2], 992), ((0.0, math.nan, 1.0, 2.0), 832),
                           ((0.0, 1.0, math.inf, 2.0), 832), ((0.0, -math.inf, 1.0, 2.0), 832)]:
            with self.assertRaises(ValueError):
                py.push(row, clock)
            self.assertEqual(py.__dict__, original_py)
            event = Event()
            ct.memset(ct.byref(event), 0x5A, ct.sizeof(event))
            event_bytes = bytes(event)
            status = self.native.en_v7_ctc_path_mean_accept(ct.byref(state), (ct.c_float * 4)(*row), clock, ct.byref(event))
            self.assertIn(status, (-2, -3))
            self.assertEqual(bytes(state), original_c)
            self.assertEqual(bytes(event), event_bytes)
        for row in (None, (1, 2, 3), (1, 2, 3, 4, 5), (0, True, 1, 2), (0, 1e100, 1, 2), (0, 10 ** 1000, 1, 2)):
            with self.assertRaises(ValueError):
                py.push(row, 832)
            self.assertEqual(py.__dict__, original_py)
        for clock in (-1, True, 832.0, reference.UINT64_MAX + 1):
            with self.assertRaises(ValueError):
                py.push(ORDERED[2], clock)
            self.assertEqual(py.__dict__, original_py)
        for next_sample in (512, 672):
            with self.assertRaises(ValueError):
                py.discontinuity(next_sample)
            self.assertEqual(self.native.en_v7_ctc_path_mean_discontinuity(ct.byref(state), next_sample), -2)
            self.assertEqual(bytes(state), original_c)
            self.assertEqual(py.__dict__, original_py)
        self.assertEqual(self.push_pair(py, state, ORDERED[2], 832)["detected"], 1)

    def test_old_identity_old_state_magic_and_invalid_parameters_are_rejected(self):
        py, state = self.new_pair(point(1e-6))
        original = bytes(state)
        parameters = Parameters.from_point(point(1e-6))
        for identity in (None, b"ctc-sequence-score-v1", b"ctc-greedy-v1", b""):
            self.assertEqual(self.native.en_v7_ctc_path_mean_init(ct.byref(state), identity, 1, ct.byref(parameters)), -1)
            self.assertEqual(bytes(state), original)
        for field, value in [("score_threshold", 0.0), ("score_threshold", -1.0),
                             ("score_threshold", math.inf), ("score_threshold", math.nan),
                             ("min_complete_margin", -1.0), ("min_window_frames", 2),
                             ("max_window_frames", 257), ("cooldown_samples", reference.UINT64_MAX)]:
            bad = Parameters.from_point(point(1e-6))
            setattr(bad, field, value)
            self.assertEqual(self.native.en_v7_ctc_path_mean_init(ct.byref(state), reference.DECODER.encode(), 1, ct.byref(bad)), -1)
            self.assertEqual(bytes(state), original)
        state.magic = 0x53435431  # Historical sequence-score magic, deliberately not accepted.
        event = Event()
        ct.memset(ct.byref(event), 0x5A, ct.sizeof(event))
        old_state, old_event = bytes(state), bytes(event)
        self.assertEqual(self.native.en_v7_ctc_path_mean_accept(ct.byref(state), (ct.c_float * 4)(*ORDERED[0]), 512, ct.byref(event)), -1)
        self.assertEqual(bytes(state), old_state)
        self.assertEqual(bytes(event), old_event)
        self.assertEqual(self.native.en_v7_ctc_path_mean_reset(ct.byref(state)), -1)

    def test_clock_and_event_counter_saturation(self):
        py, state = self.new_pair(point(1e-6, maximum=3, cooldown=5000))
        py.event_count = reference.UINT64_MAX
        state.event_count = reference.UINT64_MAX
        start = reference.UINT64_MAX - 321
        for i, row in enumerate(ORDERED):
            event = self.push_pair(py, state, row, start + 160 * i)
        self.assertEqual(event["detected"], 1)
        self.assertEqual(event["available_after_sample"], reference.UINT64_MAX - 1)
        self.assertEqual(state.cooldown_until, reference.UINT64_MAX)
        self.assertEqual(state.event_count, reference.UINT64_MAX)
        self.assertEqual(self.native.en_v7_ctc_path_mean_reset(ct.byref(state)), 0)
        py.reset()
        self.assertEqual(state.event_count, py.event_count)

    def test_constant_nonblank_bias_is_explicitly_not_a_rejection_guarantee(self):
        py, state = self.new_pair(point(1e-6, maximum=3))
        for i in range(3):
            event = self.push_pair(py, state, (0.0, 3.0, 3.0, 3.0), 512 + i * 160)
        self.assertEqual(event["detected"], 1)
        self.assertGreater(event["score"], 0)
        self.assertGreater(event["complete_margin"], 0)


if __name__ == "__main__":
    unittest.main()
