import unittest
from unittest.mock import patch
from types import SimpleNamespace

from tools.codex_assets import pcr02_r1_wo as wo


class WoStudyTest(unittest.TestCase):
    def test_replica_groups(self):
        self.assertEqual([wo.scene_group("motor", i, True) for i in range(4)],
                         ["initial/motor"] * 2 + ["extra/motor"] * 2)
        self.assertEqual(wo.scene_group("motor", 0, False), "motor")

    def test_secondary_uses_varied_xiao_and_compares_to_varied(self):
        args = SimpleNamespace(probe="control", swap="study", secondary=True)
        x, w, u, v = (bytes([i]) * (141 * 8) for i in range(4))
        weights = {((), "varied"): x + w, ((), "focused"): u + v}
        job = ("motor", (1, 0, 1, 0), (), b"clip", 2)
        with patch.object(wo.a, "run", return_value=([], None)) as ref, \
                patch.object(wo, "probe", return_value=([2], b"", [])) as study:
            result = wo.trial(args, weights, job)
        ref.assert_called_once_with("control", b"clip", "--adapt", x + w)
        study.assert_called_once_with("study", b"clip", x + w + v, 0, secondary=True)
        self.assertEqual(result, ("motor", 2, [], [2], [job[1], [], [2]]))

    def test_single_frame_sufficiency_and_necessity_are_distinct(self):
        args = SimpleNamespace(probe="control", swap="study", secondary=False)
        weights = {((), name): bytes(282*8) for name in ("varied", "focused")}
        def response(exe, pcm, header, default, index=None, trace=False):
            # Either frame alone suffices. Neither is necessary.
            ids = [2] if default or index is not None else []
            return ids, b"events", [["other", -1, 1]] * 2 if trace else []
        with patch.object(wo.a, "run", return_value=([], SimpleNamespace(stdout=b"events"))), \
                patch.object(wo, "probe", side_effect=response):
            detail = wo.trial(args, weights, ("motor", (), (), b"clip", 2))[-1]
        self.assertEqual([item[:3] for item in detail[-1]], [[0, 1, 0], [1, 1, 0]])

    def test_swap_one_in_both_directions(self):
        for i in (0, 71, 255):
            self.assertEqual(sum(wo.mask(0, i)), 1)
            self.assertEqual(sum(wo.mask(1, i)), 255)
            self.assertEqual(wo.mask(0, i)[i], 1)
            self.assertEqual(wo.mask(1, i)[i], 0)
        for i in (-1, 256):
            with self.assertRaises(ValueError):
                wo.mask(0, i)

    def test_competition_includes_other_and_blank(self):
        self.assertEqual(wo.margin([1, 2, 3, 4, 5, 4, 6]), ["other", -1, 1])
        self.assertEqual(wo.margin([9, 2, 3, 4, 5, 4, 6]), ["blank", -5, -3])
        for row in ([1] * 6, [1] * 6 + [float("nan")]):
            with self.assertRaises(ValueError):
                wo.margin(row)

    def test_trace_length_and_counts(self):
        trace = b"WO_FRAME 1 2 3 4 5 6 7\n"
        count = b"WO_COUNT 1\n"
        proc = SimpleNamespace(stdout=b"", stderr=trace + count)
        with patch.object(wo.a, "run", return_value=([], proc)):
            self.assertEqual(wo.probe(None, bytes(1440), b"", 0, trace=True)[2],
                             [["other", 1, 2]])
            for bad in (trace, count, trace + trace + count):
                proc.stderr = bad
                with self.assertRaises(ValueError):
                    wo.probe(None, bytes(1440), b"", 0, trace=True)
