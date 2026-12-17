import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","numpy")), "research environment")
class Gate54(unittest.TestCase):
    def test_independent_preserves_repeat(self):
        from tools.codex_assets.iford_budget54 import independent_pairs
        self.assertEqual(independent_pairs([(2,2,.8),(3,1,.7)],[(1,2,.9),(2,1,.6)]),
                         [(2,2,.8),(2,1,.6)])

    def test_calibration_checks_refractory_interaction(self):
        from tools.codex_assets.iford_budget54 import fit
        # Removing the first trigger exposes the second one inside the old cooldown.
        self.assertEqual(fit([[(1,1,.5),(4,2,.7)]],[[0,0]]),(51,71))
        self.assertEqual(fit([[]],[[0,0]]),(50,70))

    def test_partial_keeps_other_heads(self):
        from tools.codex_assets.iford_blend54 import torch, blend
        old = {k:torch.zeros(3) for k in ("words.bias","phones.bias","layer")}
        new = [{k:torch.full((3,),v) for k in old} for v in (1.,3.)]
        out = blend(old,new,.25,True)
        self.assertEqual(out["words.bias"].tolist(),[0.,2.,0.])
        self.assertFalse(out["phones.bias"].any())
        self.assertEqual(out["layer"].tolist(),[.5]*3)
        self.assertFalse(old["words.bias"].any())
        with self.assertRaises(ValueError):
            blend(old,new,1.1,False)

    def test_pairs_are_assigned_to_second_frame(self):
        from tools.codex_assets.iford_probe54 import np, pair_scores, peak
        w = np.array([[1,0,0],[.2,.8,0],[.3,.7,0],[1,0,0]])
        p = pair_scores(w)
        t = np.arange(1,len(w))//2
        self.assertEqual(peak(t,p[:,0],0,1),0)
        self.assertEqual(peak(t,p[:,0],1,2),.7)
        with self.assertRaises(ValueError):
            pair_scores(w[:,:2])

    def test_no_future_support_or_crossword(self):
        from tools.codex_assets.iford_fuse54 import np, agreement
        w = np.array([[1.,0,0]]*48)
        w[4:6] = [.2,.8,0]
        t = np.array([1,2,3,4,23])
        paths = np.array([[.8,.2]]*len(t))
        h = paths.copy()
        h[2] = [.2,.8]
        out = agreement(w,t,paths,h)
        np.testing.assert_allclose(out[:,0],[0,.8,0,.8,0])
        self.assertFalse(out[:,1].any())
        with self.assertRaises(ValueError):
            agreement(w,t[::-1],paths,h)
