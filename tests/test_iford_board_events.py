import unittest
from datetime import datetime

from tools.codex_assets.iford_board_events import callbacks
from tools.codex_assets.iford_events import compare


class BoardEvents(unittest.TestCase):
    start = datetime(2026, 12, 15, 19, 46, 7)
    end = datetime(2026, 12, 15, 19, 46, 8)
    prefix = "[2026-12-15 19:46:07.000000] [I] [AI_WS] Wakeup detected: "
    q = prefix + '{"sst":"wakeup","id":0,"keyword":"xiao3wo1xiao3wo1"}'
    k = prefix + '{"engine":"kws","rlt":[{"slot":0,"keyword":"小窝小窝","confidence":-1}]}'

    def test_window_and_pair(self):
        q = callbacks([self.q, self.q.replace("07.", "08."), "wakeup success count=2"],
                      "qivw", self.start, self.end)
        k = callbacks([self.k.replace(".000000", ".039999")], "kws", self.start, self.end)
        self.assertEqual(q, [[0, 0]])
        self.assertEqual(k, [[39, 0]])
        self.assertEqual(compare(dict(qivw=q, kws=k), 39)["小窝小窝"]["paired"], 1)

    def test_inconsistent_or_wrong_engine(self):
        for line in [self.k, self.q.replace('"id":0', '"id":1'), self.q[:-1]]:
            with self.assertRaises(ValueError):
                callbacks([line], "qivw", self.start, self.end)

    def test_empty_is_not_a_trial(self):
        self.assertEqual(callbacks([], "kws", self.start, self.end), [])
        with self.assertRaises(ValueError):
            callbacks([], "kws", self.end, self.start)
