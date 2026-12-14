import unittest

from tools.codex_assets import pcr02_r1_suffix_transfer as transfer


class SuffixTransferTests(unittest.TestCase):
    def test_equal_lengths_and_same_speech_onset(self):
        edges = [(None, b"AB" + bytes(19198)), (None, b"CD" + bytes(19198))]
        for gap in (0, 90):
            rows = list(transfer.batches([(6, 2, b"XY")], edges, gap))
            self.assertEqual(len(rows), 15)
            for i, k, phase, start, stop, quiet, speech in rows:
                self.assertEqual((i, k, start, stop), (6, 2, 9600+16*phase, 9601+16*phase))
                self.assertEqual(quiet[2*start:2*stop], b"XY")
                for data, (_, right) in zip(speech, edges):
                    self.assertEqual(len(data), len(quiet))
                    self.assertEqual(data[:2*stop], quiet[:2*stop])
                    self.assertEqual(data.index(right[:2]), 2*stop+32*gap)

    def test_control_reuse_and_reverse_changes(self):
        report = transfer.report([(6, 2, 0, "hit", ["miss", "hit"]),
                                  (6, 2, 2, "miss", ["miss", "hit"]),
                                  (7, 0, 0, "trigger", ["trigger", "quiet"])])
        self.assertEqual(report["totals"]["K2"]["hit/hit"], 1)
        self.assertEqual(report["affected"]["6"], {"hit/miss": 1, "miss/hit": 1})
        self.assertEqual(len(report["exceptions"]), 4)

    def test_terminal_rival_includes_blank_and_noncommand(self):
        frames = [{2093: 0., 0: 1., 27: 3.} for _ in range(6)]
        frames[0] = {2093: 10., 0: 1.}
        frames[3] = {2093: 2., 0: 3.}
        self.assertEqual(transfer.terminal(frames, 3), (-1., 0, 0))
        self.assertEqual(transfer.terminal(frames, 2), (9., -2, 0))
        self.assertEqual(transfer.terminal(frames[:2], 1), (9., -1, 0))
        with self.assertRaises(ValueError):
            transfer.terminal(frames, -1)
