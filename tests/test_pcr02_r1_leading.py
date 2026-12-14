import unittest
from itertools import accumulate
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_leading as l


class LeadingTest(unittest.TestCase):
    def test_tempo_rejects_wrong_frontend(self):
        from tools.codex_assets.pcr02_r1_tempo_pack import fit, PACK
        with patch.object(fit.s.a, "run", return_value=([], None)), \
                patch.object(l.native, "identity", return_value=(PACK, "wrong")):
            with self.assertRaisesRegex(ValueError, "frontend"):
                l.compare(("natural", 1, bytes(1280), (0, 640)), ("a", "b"), True)

    def test_build_drift(self):
        base = "PCR02_R1_K1_LIMIT:STRING=16\n"
        candidate = base+"PCR02_R1_K2_LEADING_WO:BOOL=ON\nPCR02_R1_K2_WEAK_X:BOOL=OFF\n"
        self.assertEqual(l.check_configs(base, candidate)["k1_limit"], 16)
        for other in (base, candidate.replace("16", "20"), candidate+base,
                      candidate.replace("OFF", "ON"), candidate.replace(base, "")):
            with self.assertRaises(ValueError):
                l.check_configs(base, other)

    def test_join_clock_and_no_intervening_changes(self):
        data = [(0, bytes([i, 0])*(500+i)) for i in range(1, 9)]
        ends = list(accumulate(len(x)//2 for _, x in data))
        for i in (4, 7):
            end = ends[i]
            base, pos = l.splice(data, ends, end, 0, True)
            self.assertEqual(end % 1920, pos % 1920)
            for early in (True, False):
                pcm, shifted = l.splice(data, ends, end, 120, early)
                self.assertEqual(shifted, pos+1920)
                suffix = b"".join(x for _, x in data[i-int(early):i+1])
                self.assertEqual(pcm, base[:-len(suffix)] + bytes(3840) + suffix)
        for end, gap in ((ends[2], 0), (ends[-1]+1, 120), (ends[4], 30)):
            with self.assertRaises(ValueError):
                l.splice(data, ends, end, gap, True)

    def test_event_outside_scoring_window_is_visible(self):
        events = [(2, 100, 199, 220)]
        self.assertEqual(l.score(events, 5000), 0)
        self.assertEqual(l.score(events, 4999), 1)
        with patch.object(l.native, "delivery", return_value=(None, [])), \
                patch.object(l.tail, "parse_delivery", side_effect=[events, []]):
            _, _, counts, diff = l.compare(("late480", 0, bytes(11000), 5000), ("a", "b"))
            self.assertEqual(counts["base"], 0)
            self.assertEqual(counts["base_events"], 1)
            self.assertEqual(counts["events"], 0)
            self.assertEqual(diff, [events, []])

    def test_no_duplicate_credit_or_leak_from_prefix(self):
        hit = (2, 101, 500, 640)
        self.assertEqual(l.score([hit], (100, 500)), 1)
        self.assertEqual(l.score([hit], (101, 500)), 0)
        self.assertEqual(l.score([hit, hit], (100, 500)), 0)
        self.assertEqual(l.score([(1, 101, 500, 640)], (100, 500)), 0)

    def test_first_gap_keeps_both_halves_intact(self):
        audio = b"ab"*6000
        with patch.object(l, "quiet_cut", side_effect=[6000, 2600]) as cut:
            rows = list(l.variants(audio, None))
        self.assertEqual(cut.call_args.args, (audio[:6000],))
        self.assertEqual(rows, [(f"first{ms}", audio[:2600]+bytes(32*ms)+audio[2600:])
                                for ms in (120, 180, 240)])

    def test_target_start_independent_of_prefix_length(self):
        clips = [(0, bytes(2*(900+i))) for i in range(127)]
        clips[1] = (2, b"ab"*1600)
        with patch.object(l, "transform", side_effect=lambda audio, *args: audio):
            rows = list(l.targets(clips, "ffmpeg"))
        self.assertEqual(len(rows), 54)
        for group, (prev, i, phase), pcm, (start, stop) in rows:
            self.assertEqual(start % 480, phase*16)
            self.assertTrue(pcm[:2*start].endswith(clips[prev][1]))
            self.assertEqual(stop-start, 1600+(5760 if group == "pause" else 0))
            self.assertEqual(pcm[2*stop:], bytes(8960))
