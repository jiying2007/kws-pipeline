import random
from unittest import TestCase
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_reflections as ref


class ReflectionTest(TestCase):
    def test_delay_partition_preserves_direct_path_and_draws(self):
        def signals(window):
            rng = random.Random(15)
            left, right, _ = ref.ac._simulated_rir(
                [10000, -10000], distance_m=4, azimuth_deg=-90, rt60_s=.7,
                mic_spacing_m=.06, rng=rng, reflection_window_s=window)
            return left, right, rng.getstate()
        full, early, late, direct = [signals(w) for w in (None, (0, .05), (.05, 1), (0, .001))]
        for result in (early, late, direct):
            self.assertEqual(result[2], full[2])
            self.assertEqual(list(map(len, result[:2])), list(map(len, full[:2])))
        for ch in range(2):
            self.assertNotEqual(late[ch], direct[ch])
            self.assertNotEqual(early[ch], direct[ch])
            for f, e, l, d in zip(full[ch], early[ch], late[ch], direct[ch]):
                self.assertAlmostEqual(e+l-d, f)
        for bad in ((-.01, .1), (.05, .05), (.1, .01)):
            with self.assertRaises(ValueError):
                signals(bad)

    def test_compare_identical_phases_and_reject_wrong_word(self):
        clips = {key: bytes(10) for key in ("full", "early", "late", "direct")}
        results = [([1], None), ([2], None), ([2, 2], None), ([], None)]
        with patch.object(ref, "render", return_value=clips), patch.object(
                ref.s.a, "run", side_effect=results), patch.object(
                ref.s.t, "identity", return_value=(ref.s.t.FOLDED, ref.s.t.PACK)):
            _, _, counts, _ = ref.evaluate((None, "scene", "0", 2, b"", 0, bytes(10), [9]))
            self.assertEqual(counts["early_gain"], 1)
            self.assertEqual(counts["late_wrong"], 1)
            self.assertEqual(counts["full_wrong"], 1)
            self.assertEqual(counts["direct_gain"], 0)
            with self.assertRaises(ValueError):
                ref.evaluate((None, "scene", "0", 2, b"", 0, bytes(8), [9]))
