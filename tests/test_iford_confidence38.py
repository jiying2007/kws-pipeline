import importlib.util
import unittest

from tools.codex_assets.iford_confidence38 import header, evidence, scores
from tools.codex_assets.iford_distill35 import widen_mixed
from tools.codex_assets.iford_factorial import backbone


class GateTest(unittest.TestCase):
    def test_wrong_graph_rejected(self):
        with self.assertRaises(ValueError):
            header({"graph":"unrelated"})

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"research numpy")
    def test_causal_features(self):
        import numpy as np
        rng = np.random.default_rng(38)
        words = rng.dirichlet([1]*3,80)
        phones = rng.dirichlet([1]*6,80)
        v = evidence(words,phones)
        np.testing.assert_allclose(v[:39],evidence(words[:40],phones[:40]))
        np.testing.assert_allclose(v[:,:,0],np.minimum(words[:-1,1:],words[1:,1:]))
        np.testing.assert_allclose(v[0,:,1],words[:2,1:].sum(0)/6)
        np.testing.assert_allclose(v[-1,:,1],words[-6:,1:].mean(0))
        with self.assertRaises(ValueError):
            scores(v,{"weights":[[0.]*7,[float("nan")]*7]})

    @unittest.skipUnless(importlib.util.find_spec("torch"),"research torch")
    def test_widen_preserves_both_outputs(self):
        import torch
        torch.manual_seed(38)
        teacher = backbone(torch,"mixed",64)
        student = backbone(torch,"mixed",128)
        widen_mixed(torch,student,teacher,38)
        x = torch.randn(2,32,192)
        torch.testing.assert_close(student(x),teacher(x),atol=2e-5,rtol=2e-5)
        self.assertFalse(torch.equal(student.words.weight[:,0],student.words.weight[:,1]))
        with self.assertRaises(ValueError):
            widen_mixed(torch,teacher,student,38)
