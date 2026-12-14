import unittest

from tools.codex_assets import pcr02_r1_greeting_gap as gap


class GreetingGap(unittest.TestCase):
    def test_transcript_only(self):
        names = ["src/"+str(i) for i in range(12)]
        words = {str(i): "你好" if i%2 else "你好米" for i in range(12)}
        self.assertEqual(gap.schedule(names, words, 2), [5, 9])
        with self.assertRaises(ValueError):
            gap.schedule(names, words, 6)

    def test_lengths_positions_and_following_content(self):
        clips = [b"aa", b"gg", b"zz", b"hh", b"xx"]
        probes = [(1, b"11"), (2, b"2222")]
        reference = None
        for delay in gap.GAPS:
            data, targets = gap.assemble(clips, [1, 3], probes, delay)
            if reference is None:
                reference = len(data), targets
            self.assertEqual((len(data), targets), reference)
            for (_, start, end), (_, payload), prefix, suffix in zip(
                    targets, probes, (b"gg", b"hh"), (b"zz", b"xx")):
                self.assertEqual(data[2*start:2*end], payload)
                self.assertEqual(data[2*end:2*end+2], suffix)
                self.assertEqual(data[2*start-2-32*delay:2*start], prefix+bytes(delay*32))

    def test_reject_bad_positions(self):
        for idx in ([1, 1], [-1, 0], [0, 2], [1, 0], [0]):
            with self.assertRaises(ValueError):
                gap.assemble([b"xx"]*3, idx, [(2, b"ok")]*2, 240)

    def test_cross_requires_k1_straddling_k2_start(self):
        events = [(0, 2, 200, 400, 1, 100, 350),
                  (1, 2, 600, 800, 1, 601, 790),
                  (2, 1, 900, 990, 1, 820, 950),
                  (3, 2, 1200, 1400, 1, 800, 1150)]
        result = gap.window_counts(dict(local=dict(missed=[0], extra_bounds=events),
                                        quiet=dict(missed=[], extras=0)))
        self.assertEqual((result["cross_k1"], result["cross_with_miss"],
                          result["other_extras"]), (1, 1, 3))
