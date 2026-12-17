import importlib.util
import unittest

from tools.codex_assets.iford_gate35 import propose, decide
from tools.codex_assets.iford_select35 import select


class Cascade35Test(unittest.TestCase):
    def test_shared_refractory_and_finite_lookahead(self):
        pairs = [(0,1,.49),(1,2,.5),(13,2,.66),(14,2,.9),(30,1,.8),(31,1,.51)]
        self.assertEqual(list(propose(pairs,.5,6)),[(0,6,2,.66),(15,21,1,.51)])

    def test_conditional_bypass_and_matching_verification(self):
        rows = [[1,7,1,.5,0],[17,23,2,.63,.49],[33,39,2,.63,.5],[49,55,2,.64,0]]
        self.assertEqual(decide(rows,[.5,.64]),[[7,1],[39,2],[55,2]])

    def test_calibration_uses_all_caps(self):
        a = {t:int(t<63) for t in range(50,102)}
        b = {t:int(t<71) for t in range(50,102)}
        self.assertEqual(select([(a,b,1),(a,b,0)]),(63,71))
        self.assertIsNone(select([({t:1 for t in a},b,0)]))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"research torch")
    def test_margin_excludes_unlabelled_background(self):
        import torch
        from tools.codex_assets.iford_distill35 import margin_loss
        scores = torch.zeros(1,9,4,requires_grad=True)
        loss = margin_loss(torch,scores,torch.tensor([[1,2,0,0]]),
                           torch.tensor([[False,False,True,False]]))
        loss.backward()
        self.assertLess(scores.grad[0,1,0].item(),0)
        self.assertLess(scores.grad[0,2,1].item(),0)
        self.assertGreater(scores.grad[0,1,2].item(),0)
        self.assertEqual(scores.grad[0,:,3].abs().sum().item(),0)
