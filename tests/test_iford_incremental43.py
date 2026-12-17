import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy","torch")), "research environment")
class Stream43(unittest.TestCase):
    def test_causal_history(self):
        import numpy as np
        from tools.codex_assets.iford_incremental43 import stream
        count=[]
        def runner(x,cache):
            count.append(len(count))
            for i,s in enumerate(cache):
                self.assertTrue((s==count[-1]*(i+1)).all())
            return [np.zeros((1,1,10,2601))]+[s+i+1 for i,s in enumerate(cache)]
        rows=list(stream(runner,np.zeros((43,400))))
        self.assertEqual([n for n,*_ in rows],[10,20,30,40])
        self.assertEqual(rows[-1][-1][::128].tolist(),[4,8,12,16])
        count.clear()
        self.assertEqual(list(stream(runner,np.zeros((10,400))))[0][-1][0],0)

    def test_repeated_onsets_and_cross_chunk(self):
        import numpy as np
        from tools.codex_assets.iford_fusion43 import scores
        q=np.zeros((2,10,5))
        h=np.zeros((2,512))
        head=[np.zeros(512),np.ones(512),np.zeros((16,512)),np.zeros(16),
              np.zeros((2,16)),np.zeros(2)]
        q[0,8,3]=q[0,9,4]=q[1,0,3]=1
        self.assertFalse(scores(q,h,head)[0].any())
        q[1,2,4]=.5
        self.assertGreater(scores(q,h,head)[0][1,1],.8)
        q[1,2,4]=float("nan")
        with self.assertRaises(ValueError):
            scores(q,h,head)

    def test_duplicate_and_alternation(self):
        import numpy as np
        from tools.codex_assets.iford_fusion43 import merge
        ranks=np.array([[.9,.1],[.2,.8],[.6,.5]])
        self.assertEqual(merge([[12,1],[24,2]],[10,20,40],ranks,(.6,.7)),
                         [[10,1],[20,2],[40,1]])

    def test_probe_size(self):
        from tools.codex_assets.iford_probe43 import compare
        with self.assertRaises(ValueError):
            compare(None,b"")

    def test_probe_joint_consistency(self):
        import numpy as np
        from tools.codex_assets.iford_probe43 import decision_trace
        q = np.zeros((10, 5))
        q[range(4), [3, 4, 3, 4]] = 1
        out = np.array([[0., .81, 0., .9]])
        peaks = decision_trace({"board": q, "fp": q * .25}, out, 2)
        self.assertAlmostEqual(peaks["fp"], .45)
        out[0, 3] = .7
        with self.assertRaises(ValueError):
            decision_trace({"board": q}, out, 2)
