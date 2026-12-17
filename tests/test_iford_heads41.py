import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","numpy")), "research environment")
class Heads41(unittest.TestCase):
    def test_independent_soft_and_correction(self):
        from tools.codex_assets.iford_eval41 import evaluate
        def run(proposed,hard,soft):
            return evaluate(bytes([0,2])*640*15,[(0,15,1,"")],[""],proposed,None,
                            lambda t: (hard,soft),True,True,set(range(8,15)) if proposed else set(),
                            scan_soft=(.75,.75),correction=.60)
        self.assertEqual(run([], [0,0], [.75,.1])["extra"], [[14,1,"independent-soft"]])
        self.assertFalse(run([], [0,0], [.74,.1])["events"])
        base=[(8,14,2,-1)]
        self.assertEqual(run(base,[.61,0],[0,0])["extra"], [[14,1,"corrected"]])
        self.assertFalse(run(base,[.61,.1],[0,0])["events"])
        self.assertFalse(run(base,[.59,0],[0,0])["events"])

    def test_coverage_counts_trials_not_proposals(self):
        from tools.codex_assets.iford_eval41 import candidate_coverage
        spans = [(0,10,1,""), (10,20,1,""), (20,30,1,""), (30,40,0,"")]
        run = dict(candidates=[[2,2],[3,2],[12,1],[13,2]],events=[[5,1],[22,1],[23,1]],
                   extra=[[5,1,"independent"],[22,1,"independent"]])
        self.assertEqual(candidate_coverage(spans,run)[0],
                         dict(correct=1,wrong_only=1,absent=1,scan_recovered=1))

    def test_temporal_separation(self):
        import numpy as np
        from tools.codex_assets.iford_heads41 import secondary
        a = np.zeros((4,2601),np.float32)
        a[np.arange(4),[1462,2093,1462,2093]]=18
        self.assertGreater(secondary(a)[1],-0.01)
        self.assertLess(secondary(a[:3])[1],-20)
        a[1,2000]=40
        self.assertLess(secondary(a)[1],-20)

    def test_old_tail(self):
        import numpy as np
        from tools.codex_assets.iford_heads41 import secondary
        a = np.zeros((24,2601),np.float32)
        a[np.arange(4),[1027,1401,1462,2093]]=20
        self.assertGreater(secondary(a[:23])[0],-.01)
        self.assertLess(secondary(a)[0],-15)

    def test_no_candidate_needed(self):
        from tools.codex_assets.iford_eval41 import evaluate
        raw = bytes([0,2])*640*30
        def check(t):
            return [1.,0.],[0.,0.]
        def run(data,busy):
            return evaluate(data,[(0,30,1,"")],[""],[],None,check,False,True,busy)
        self.assertEqual(run(raw,set())["events"],[[14,1]])
        self.assertEqual(run(raw,{14})["events"],[[29,1]])
        self.assertFalse(run(bytes(len(raw)),set())["requests"])

    def test_soft_requires_no_competing_word(self):
        from tools.codex_assets.iford_eval41 import evaluate
        def run(other):
            return evaluate(bytes(12800),[(0,10,2,"")],[""],[(2,8,2,-1)],None,
                            lambda t: ([other,0],[0,.7]),True,False,set())
        self.assertEqual(run(0)["events"],[[8,2]])
        self.assertFalse(run(.9)["events"])
