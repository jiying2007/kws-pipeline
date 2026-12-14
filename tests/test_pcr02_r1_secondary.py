import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tools.codex_assets import pcr02_r1_secondary as s


class SecondaryTest(unittest.TestCase):
    def test_decoder_pair_receives_identical_pcm_without_parameter_prefix(self):
        args = SimpleNamespace(baseline="base", study="candidate")
        batch = [("splice", (2,), 0, b"ab" * 1000), ("accepted", (1,), 2, b"xy" * 1000)]
        pcm = batch[0][-1] + batch[1][-1]
        with patch.object(s.a, "run", return_value=([], None)) as run, \
                patch.object(s.t, "identity", return_value=(s.t.FOLDED, s.t.PACK)), \
                patch.object(s.t, "bounds", side_effect=[[(2, 10, 900), (2, 1100, 1900)],
                                                         [(2, 1100, 1900)]]):
            stats, pairs = s.compare(args, None, batch)
        self.assertEqual([c.args for c in run.call_args_list],
                         [(p, pcm, None, b"") for p in ("base", "candidate")])
        self.assertEqual(stats, {})
        self.assertEqual(pairs, [([(2, 10, 900)], []), ([(2, 100, 900)], [(2, 100, 900)])])

    def test_phase_scan_retains_fractional_ms(self):
        def replay(path, data, **kwargs):
            shift = len(data)//2 - 96000 - 1000 - 16000
            return [], shift
        def trace(shift, ids):
            return [(2, 96100, 96500)] if shift in (7, 479) else []
        with patch.object(s.a, "run", side_effect=replay), \
                patch.object(s.t, "identity", return_value=(s.t.FOLDED, s.t.PACK)), \
                patch.object(s.t, "bounds", side_effect=trace):
            self.assertEqual(s.phase_scan(None, bytes(2000)), [[7, [2]], [479, [2]]])

    def test_aligned_silence_preserves_grids_and_local_bounds(self):
        batch = [("first", (), 1, bytes(4000)), ("second", (2,), 0, bytes(5000))]
        calls = []
        def replay(path, data, **kwargs):
            calls.append(len(data)//2)
            return [], None
        with patch.object(s.a, "run", side_effect=replay), \
                patch.object(s.t, "identity", return_value=(s.t.FOLDED, s.t.PACK)), \
                patch.object(s.t, "bounds", side_effect=[[(2, 2100, 3100)],
                                                         [(2, 96180, 97180)], []]):
            record, = s.context_checks(None, batch)
        self.assertEqual(record["phase"], 80)
        self.assertEqual(record["events"], [(2, 100, 1100)])
        self.assertEqual(record["aligned"], record["events"])
        self.assertEqual(record["reset"], [])
        self.assertEqual(calls, [4500, 96080+2500+16000, 2500+16000])

    def test_sources_exclude_derivatives_and_unaccepted_train(self):
        train = [(0, "a", (1,), b"a")]
        cases = [("train", 1, 1, b"b", "rejected"),
                 ("scene-derived", 0, 2, b"c", "accepted"),
                 ("cosy", 0, 2, b"d", "accepted")]
        self.assertEqual(list(s.split(cases, train)), cases[2:])
        for p in (b"a", b"d"):
            with self.assertRaises(ValueError):
                list(s.split(cases + [("extra", 1, 1, p, "accepted")], train))

    def test_end_sample_assigns_event_and_retains_cross_boundary(self):
        rows = [(2, 50, 100), (1, 89, 105), (2, 120, 200)]
        self.assertEqual(s.partition(rows, [100, 100, 80]),
                         [[(2, 50, 100)], [(1, -11, 5), (2, 20, 100)], []])
        with self.assertRaises(ValueError):
            s.partition(rows, [199])

    def test_counter_integrity(self):
        ok = b"WO_STRICT 2 1 1\n"
        self.assertEqual(s.counters(ok, 1200)["changed"], 1)
        for bad in (b"", ok + ok, b"WO_STRICT 3 0 0", b"WO_STRICT 2 1 2", b"WO_STRICT 2 3 0"):
            with self.assertRaises(ValueError):
                s.counters(bad, 1200)

    def test_reject_unknown_residual(self):
        with self.assertRaises(ValueError):
            s.get_row(b"", bytes(2256))
