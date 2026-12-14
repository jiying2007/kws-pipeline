import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_forecast as forecast


class ForecastTest(unittest.TestCase):
    def test_outcomes_and_prior_immutability(self):
        prior = [(1, 640)]
        trial = prior + [(2, 1920)]
        for future, expected in (([], ("new", None)), ([(1, 1920)], ("changed_word", None)),
                                 ([(2, 1920)], ("same", 640)), ([(2, 3200)], ("shifted", 1920))):
            self.assertEqual(forecast.compare(prior + future, trial, 1280), expected)
        with self.assertRaises(ValueError):
            forecast.compare(prior, [], 640)
        self.assertEqual(forecast.compare([], trial, 0), ("multiple", None))
        self.assertEqual(forecast.compare(prior, prior, 640), ("none", None))

    def test_discarded_branch_no_future_leakage(self):
        pcm = b"ab"*3600 + bytes(8000)
        observed = []
        def replay(exe, model, x):
            observed.append(x)
            return None, [(1, 1920)] if x == pcm else [(1, len(x)//2)]
        with patch.object(forecast.clock.audit, "replay", side_effect=replay):
            events, trials = forecast.forecast(None, pcm, 3600)
        self.assertEqual(events, [(1, 1920)])
        self.assertEqual([row[0] for row in trials], [640, 1280])
        self.assertEqual(observed, [pcm, pcm[:1280]+bytes(5120), pcm[:2560]+bytes(5120)])

    def test_scan_covers_all_complete_blocks(self):
        self.assertEqual(list(forecast.cuts(4159)), [1280, 1920, 2560, 3200, 3840])
        with patch.object(forecast.clock.audit, "replay", return_value=(None, [])) as replay:
            forecast.forecast(None, bytes(20000), 4159, sweep=True)
        self.assertEqual(replay.call_count, 7)

    def test_pending_rejects_early_wrong_word_even_with_same_time(self):
        pcm = b"ab"*8000
        def replay(exe, model, value):
            prior = [(1, 640)]
            if value == pcm:
                return None, prior + [(2, 6400)]
            return None, prior + ([(1, 6400)] if len(value) == 12800 else [])
        with patch.object(forecast.clock.audit, "replay", side_effect=replay):
            row = forecast.pending_trials(None, pcm, 2*4480, 4)
        self.assertEqual(row["trials"], [[3840, (1, 6400), "changed_word", None]])
        self.assertEqual(row["last"], (2, 6400))
