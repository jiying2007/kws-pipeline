import unittest

from tools.codex_assets.pcr02_joint_callbacks import check_change, LOCAL_END, REMOVED, RETAINED
from tools.codex_assets.pcr02_joint_callbacks import check_guard, GUARD_REMOVED, RHYTHM_CASES


class JointCallbacks(unittest.TestCase):
    def test_guard_overlap(self):
        target = (2, LOCAL_END)
        both = [(2, 43440), target]
        check_guard("retained", "13803120", both, [])
        check_guard("retained", "13828080", [(2, 42480), target], [target])
        kept = [(2, 38160), target]
        check_guard("retained", "43354320", kept, kept)
        for old, new in ((both, [target]), (both, both[:1]), ([target], [])):
            with self.assertRaises(ValueError):
                check_guard("retained", "13803120", old, new)
        with self.assertRaises(ValueError):
            check_guard("retained", "43354320", kept, [target])

    def test_guard_controls(self):
        self.assertEqual(len(set(GUARD_REMOVED) & set(RETAINED)), 6)
        self.assertEqual(len({(i, l, r, ms) for i, l, r, offsets in RHYTHM_CASES
                              for ms in offsets}), 11)
        check_guard("wu", "", [], [])
        check_guard("removed", str(REMOVED[0]), [], [])
        check_guard("rhythm", "", [(2, 720)], [(2, 720)])
        for kind, key, old, new in (("rhythm", "", [], []), ("wu", "", [(1, 720)], []),
                                    ("removed", "123", [], []),
                                    ("removed", str(RETAINED[0]), [], [])):
            with self.assertRaises(ValueError):
                check_guard(kind, key, old, new)

    def test_keep_overlapping_event(self):
        early, target = (2, 43440), (2, LOCAL_END)
        before = [early, target]
        check_change("removed", before, [early])
        check_change("retained", before, before)
        for output in ([], [target], before, [(2, 43441)]):
            with self.assertRaises(ValueError):
                check_change("removed", before, output)
        for old in ([early], [target, target], [(1, LOCAL_END)]):
            with self.assertRaises(ValueError):
                check_change("retained", old, old)

    def test_controls(self):
        self.assertEqual(len(set(REMOVED + RETAINED)), 23)
        k1, k2 = [(1, 720)], [(2, 720)]
        check_change("split", k2, k2)
        check_change("slow", k1, k1)
        check_change("wu", k1, [])
        check_change("residual", k1, k1)
        for kind, old, new in (("slow", k1, []), ("split", k1, k1),
                               ("wu", [], []), ("residual", k1, [(1, 1200)])):
            with self.assertRaises(ValueError):
                check_change(kind, old, new)
