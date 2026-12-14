import unittest
from unittest.mock import patch
from tools.codex_assets import pcr02_r1_voice as voice
from tools.codex_assets import pcr02_r1_spectrum as spectrum


class VoiceTest(unittest.TestCase):
    def test_row_isolation_includes_bias(self):
        x, w, u, v = (bytes([i]) * (141 * 8) for i in range(4))
        self.assertEqual(voice.single_rows(x + w, u + v), {"xiao": u + w, "wo": x + v})
        with self.assertRaises(ValueError):
            voice.single_rows(x + w, u)

    def test_guard_excludes_positives_and_held_out_negatives(self):
        cache = {(i, kind): ((i, kind), None, voice.a.LABELS[word])
                 for i, word in enumerate(("窝小窝", "你好小窝", "小窝小窝", "你好你好", "窝小窝"))
                 for kind in ("anchor", "clean", "evaluated")}
        self.assertEqual(voice.negative_frames(cache, (0, 1, 2, 3)),
                         [(0, "anchor"), (0, "clean"), (3, "anchor"), (3, "clean")])

    def test_guard_preserves_unobserved_direction(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional CPU PyTorch")
        base = torch.zeros((2, 141), dtype=torch.float64)
        focused = torch.ones_like(base)
        x = torch.zeros_like(base)
        x[:, 0] = 1
        args = (torch, base.numpy().tobytes(), focused.numpy().tobytes())
        buf, stats = voice.constrain(*args, [x])
        result = torch.frombuffer(bytearray(buf), dtype=torch.float64).reshape_as(base)
        torch.testing.assert_close(result[:, 1:], focused[:, 1:])
        torch.testing.assert_close(result[:, 0], focused[:, 0] / 1411)
        self.assertLess(stats["rms"][1], stats["rms"][0])
        for invalid in ([], [base]):
            with self.assertRaises(ValueError):
                voice.constrain(*args, invalid)

    def test_focus_only_changes_k2_rooms(self):
        train = self.train + [(5, "B", (3, 4, 3, 4), b"xx")]
        fit, _ = voice.schedule(train, self.test, 0)
        jobs = voice.focus_motor(train, fit)
        self.assertEqual(len(jobs), len(fit))
        for i, *_ in train:
            for n in range(2):
                control = fit[i, "varied", n]
                candidate = jobs[i, "focused", n]
                self.assertEqual(jobs[i, "varied", n], control)
                self.assertEqual(candidate[:2], control[:2])
                if i == 5:
                    self.assertNotEqual(candidate[2], control[2])
                    self.assertEqual(candidate[2][-1], "motor")
                    self.assertNotIn(candidate[2], voice.TEST.values())
                else:
                    self.assertEqual(candidate, control)

    def test_noise_substitution(self):
        job = (b"aa", 820006, voice.TEST["white"])
        with patch.object(spectrum, "render", side_effect=lambda value: value):
            swaps = spectrum.controls(job)
        self.assertEqual(set(swaps), {"motor", "media", "fan", "white"})
        for name, (pcm, seed, scene) in swaps.items():
            self.assertEqual((pcm, seed, scene[:-1]), (job[0], job[1], job[2][:-1]))
            self.assertEqual(name, scene[-1])
        with self.assertRaises(ValueError):
            spectrum.controls((job[0], job[1], voice.TEST["fan"]))

    def setUp(self):
        self.train = [(0, "A", (1,), b"aa"), (2, "B", (2,), b"bb"), (4, "A", (3,), b"cc")]
        self.test = [("A", 1, b"dd"), ("C", 0, b"ee")]

    def test_no_voice_or_audio_reuse(self):
        self.assertEqual(voice.folds(self.train, self.test), {"A": (2,), "C": (0, 2, 4)})
        with self.assertRaises(ValueError):
            voice.folds(self.train, [("C", 0, b"cc")])
        with self.assertRaises(ValueError):
            voice.folds(self.train[:1], self.test)

    def test_matched_fit_seeds_disjoint_evaluation(self):
        def seeds(jobs):
            return {seed for _, seed, _ in jobs.values()}
        first, scenes = voice.schedule(self.train, self.test, 0)
        second, repeat = voice.schedule(self.train, self.test, 1)
        self.assertEqual(first, second)
        self.assertEqual(len(scenes), 16)
        self.assertFalse(seeds(first) & (seeds(scenes) | seeds(repeat)))
        self.assertFalse(seeds(scenes) & seeds(repeat))
        for i, *_ in self.train:
            for n in range(2):
                x = first[i, "fixed", n]
                y = first[i, "varied", n]
                self.assertEqual(x[:2], y[:2])
                self.assertNotEqual(x[2], y[2])

    def test_duplicate_train_id(self):
        with self.assertRaises(ValueError):
            voice.schedule(self.train + self.train[:1], self.test, 0)
