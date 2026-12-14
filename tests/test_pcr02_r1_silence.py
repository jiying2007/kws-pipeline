import struct
import subprocess
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_silence as s


class SparseSilenceTest(unittest.TestCase):
    def test_business_matrix_preserves_edges_and_silence(self):
        clips = [struct.pack("<h", i+1)*4800 for i in range(64)]
        rows = list(s.business_cases(clips))
        cases = dict(rows)
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(cases), 24)
        self.assertEqual(cases["edge_9_229"], bytes(19200+458)+clips[9]+bytes(8000))
        self.assertEqual(cases["pulse_None"], clips[61]+bytes(8960))
        self.assertEqual(cases["pulse_175"], clips[61]+bytes(350)+b"\x01"+bytes(8609))
        self.assertEqual(cases["suffix_12"], clips[61]+clips[12][:8960])
        self.assertEqual(cases["gaps"], b"".join(x+bytes(32000) for x in clips))

    def test_business_uses_actual_delivery_and_rejects_drift(self):
        control = subprocess.CompletedProcess([], 0, b"event")
        events = [(1, 99), (2, 110)]
        data = [("speech", bytes(111*1280))]
        with patch("tools.codex_assets.pcr02_pending_native.delivery") as delivery, \
                patch("tools.codex_assets.pcr02_pending_native.native") as driver:
            s.business(["a", "b"], "driver", data, True)
            delivery.assert_not_called()
            driver.assert_not_called()
            delivery.return_value = (control, [])
            with self.assertRaisesRegex(ValueError, "K1 onset"):
                s.business(["a", "b"], "driver", [("edge_9_229", bytes(66058))], False)
            with self.assertRaisesRegex(ValueError, "K2 onset"):
                s.business(["a", "b"], "driver", [("edge_35_79", bytes(49118))], False)
            delivery.return_value = (control, events)
            s.business(["a", "b"], "driver", data, False)
            driver.assert_called_once_with("driver", data[0][1], events)
            delivery.side_effect = [(control, events), (control, [(1, 99), (2, 109)])]
            with self.assertRaisesRegex(ValueError, "changed"):
                s.business(["a", "b"], "driver", data, False)
            self.assertEqual(driver.call_count, 1)

    def test_phase_selection_matches_sliding_windows(self):
        for values in ({}, {0: 1}, {799: -1}, {0: 2, 160: 1, 399: -1, 430: 1, 799: -32768},
                       {18: 1, 417: -1, 419: 1, 765: 2}):
            data = [values.get(i, 0) for i in range(800)]
            pcm = struct.pack("<800h", *data)
            expected = []
            for n in range(480):
                stream = [0]*(480+n) + data + [0]*480
                if any(sum(map(abs, stream[i:i+400])) == 1
                       for i in range(0, len(stream)-399, 160)):
                    expected.append(n)
            self.assertEqual(s.affected_offsets(pcm), expected)

    def test_partial_last_window_is_not_counted(self):
        self.assertEqual(s.counts(bytes(2*559)), dict(frames=1, unit=0, zero=1))
        self.assertEqual(s.counts(bytes(2*559)+b"\xff\xff"), dict(frames=2, unit=1, zero=1))
        with self.assertRaises(ValueError):
            s.counts(bytes(801))

    def test_abba_checks_boundaries_even_for_same_ids(self):
        event = (("m", "p"), b"event", [640], [b"bound"])
        with patch.object(s, "measure", side_effect=[(event, n) for n in (4, 1, 3, 6)]) as run:
            result = s.benchmark(("a", "b"), b"x", 1)
            self.assertEqual(result["median_ratio"], 0.4)
            self.assertEqual([c.args[0] for c in run.call_args_list], list("abba"))
        with patch.object(s, "measure", side_effect=[(event, 4), ((*event[:3], [b"new"]), 1)]):
            with self.assertRaisesRegex(ValueError, "boundaries"):
                s.benchmark(("a", "b"), b"x", 1)
