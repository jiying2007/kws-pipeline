import json
import unittest

from tools.codex_assets.pcr02_r1_tail import measure
from tools.codex_assets.pcr02_field_pair import word_ends, endpoint_summary


class TailTests(unittest.TestCase):
    def test_dependency_and_delivery(self):
        counts = measure(2, 1260, [], [(2, 720, 1680, 1920)])
        self.assertEqual(counts["dependency_1"], 1)
        self.assertEqual(counts["callback_2"], 1)
        self.assertEqual(counts["new_k2"], 1)

    def test_prefix_and_extra(self):
        hit = (1, 720, 1200, 1280)
        with self.assertRaises(ValueError):
            measure(1, 1280, [hit], [])
        for event in [(1, 1680, 2160, 2560), (2, 720, 1680, 1920), (1, 720, 6480, 7040)]:
            count = measure(1, 1280, [], [event])
            self.assertEqual((count["extra"], count["matched"]), (1, 0))
        self.assertEqual(measure(0, 1280, [hit], [hit])["negative_events"], 1)

    def test_marks(self):
        cases = {"a": ("human_clip", 1, None, 3200), "b": ("development", 0, None, 1600)}
        def row(key, end):
            return json.dumps(dict(pcm_sha256=key, word_end_sample=end))
        mark = row("a", 1600)
        self.assertEqual(word_ends([mark], cases), {"a": 1600})
        for lines in ([], [mark, mark], [row("b", 1)], [row("c", 1)], [row("a", 3201)],
                      [row("a", 0)], [row("a", True)], [row("a", 1.5)]):
            with self.assertRaises(ValueError):
                word_ends(lines, cases)

    def test_offsets(self):
        cases = {k: ("human_clip", 1, None, 3200) for k in "abcd"}
        marks = dict.fromkeys(cases, 1600)
        report, = endpoint_summary(cases, marks, dict(a=[1], b=[1], c=[], d=[1, 1]),
                                   dict(a=[1280], b=[2560], c=[], d=[640, 1280]))
        self.assertEqual(report["before_word_end"], 1)
        self.assertEqual(report["max_offset_ms"], 60)
        self.assertEqual(report["median_offset_ms"], 20)
        self.assertEqual(report["min_tail_ms"], 100)
        self.assertEqual(report["outcomes"], dict(hit=2, miss=1, wrong_or_multiple=1))
