import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_cut_alignment as a


class CutAlignmentTest(unittest.TestCase):
    def test_intact_counts_lost_k2_and_wrong_word(self):
        with patch.object(a.s.a, "run", side_effect=lambda path, *args, **kwargs:
                          ([2] if path == "before" else [1], None)), \
                patch.object(a.s.t, "identity", return_value=(a.s.t.FOLDED, a.s.t.PACK)), \
                patch.object(a.s.t, "bounds", side_effect=lambda proc, ids: [(ids[0], 0, 10)]):
            counts, delta = a.replay(("before", "after"), b"ab", label=2)
        self.assertEqual(counts["loss"], 30)
        self.assertEqual(counts["wrong_multiple"], 30)
        self.assertEqual(len(delta), 30)

    def test_subphase_preserves_all_suffix_samples(self):
        pcm = b"ab"*6000 + b"cd"*2000
        with patch.object(a.f, "quiet_cut", side_effect=[12000, 6000]):
            pre, tail, joined = a.pieces(pcm, 45, 150, True)
        self.assertEqual(pre, pcm[:7440])
        self.assertEqual(tail, pcm[12000:])
        self.assertEqual(joined, bytes(14) + pre + bytes(4800) + tail)
        self.assertEqual(a.shorten(pre, joined, True, 0), joined)
        reduced = a.shorten(pre, joined, True, 10)
        self.assertEqual(reduced, bytes(14) + pre[:-320] + bytes(5120) + tail)
        self.assertEqual(len(reduced), len(joined))
        for ms in (-1, 233):
            with self.assertRaises(ValueError):
                a.shorten(pre, joined, True, ms)
        with self.assertRaises(ValueError):
            a.shorten(pre, joined, False, 10)

    def test_no_equivalence_between_homophones_and_exact_text(self):
        self.assertEqual(a.classify("小窝", "小窝", "小窝小窝"), "pair_pair")
        self.assertEqual(a.classify("小", "小窝", "小窝小窝"), "context")
        self.assertEqual(a.classify("小我", "小窝", "小窝小窝"), "context")
        self.assertEqual(a.classify("小窝", "小窝", "小窝小我"), "other")
        self.assertEqual(a.classify("", "", ""), "other")
        self.assertEqual(a.classify(None, "小窝", "小窝小窝"), "too_short")

    def test_replay_rejects_wrong_identity(self):
        with patch.object(a.s.a, "run", return_value=([], None)), \
                patch.object(a.s.t, "identity", return_value=("wrong", a.s.t.PACK)):
            with self.assertRaisesRegex(ValueError, "identity"):
                a.replay(("before", "after"), bytes(64))

    def test_sample_offsets_include_all_integer_milliseconds(self):
        def render(phases):
            seen = []
            def run(path, pcm, expected_model):
                if path == "after":
                    seen.append(pcm)
                return [], None
            with patch.object(a.s.a, "run", side_effect=run), \
                    patch.object(a.s.t, "identity", return_value=(a.s.t.FOLDED, a.s.t.PACK)), \
                    patch.object(a.s.t, "bounds", return_value=[]):
                counts, changes = a.replay(("before", "after"), b"ab", phases)
            self.assertFalse(changes)
            self.assertEqual(counts["total"], len(seen))
            return seen
        samples = render(True)
        self.assertEqual(len(samples), 480)
        self.assertEqual(samples[::16], render(False))
        self.assertEqual(len(samples[-1]) - len(samples[0]), 958)
