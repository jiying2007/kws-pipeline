import importlib.util
import unittest

from tools.codex_assets.iford_factorial import dip_repeat, repeat_pair_loss
from tools.codex_assets.iford_word_budget import candidates, fit, replay, sustained
from tools.codex_assets.iford_word_replay import detect


class BudgetTest(unittest.TestCase):
    def test_confirmation_duration(self):
        pairs = [[1,1,.7],[2,1,.6],[3,1,.8],[5,1,.9],[6,2,.9],[7,2,.8]]
        self.assertEqual(list(sustained(pairs,2)),pairs)
        self.assertEqual(list(sustained(pairs,4)),[[3,1,.6]])
        self.assertEqual(list(sustained(pairs,5)),[])

    def test_shared_cooldown_and_ties(self):
        import random
        rng = random.Random(34)
        rows = [[.1,.45,.45]]*3+[[rng.random() for _ in range(3)] for _ in range(1200)]
        pairs = candidates(rows)
        for t in (30,45,50,83,99):
            ref = detect(rows,t/100)
            self.assertEqual(replay(pairs,(t,t)),[list(v) for v in zip(ref["hit_blocks"],ref["events"])])

    def test_calibration_requires_per_word_caps(self):
        pairs = [(1,1,.65),(40,2,.51)]
        self.assertEqual(fit([(pairs,{0,20},[0,1])]),(66,30))
        self.assertIsNone(fit([([(2,1,1.)],{1},[0,0])]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs research torch")
class RepeatSupervisionTest(unittest.TestCase):
    def test_pair_minimum_and_hard_selection(self):
        import torch
        # Hard clip contains a single isolated spike. The easy clip has two adjacent peaks.
        logits = torch.zeros(2, 3, 4)
        logits[0,2,1] = 8
        logits[1,2,:2] = 8
        logits.requires_grad_()
        y = torch.full((2,4), 2)
        loss = repeat_pair_loss(torch, logits, y)
        torch.testing.assert_close(loss, torch.tensor(3.).log())
        loss.backward()
        self.assertEqual(logits.grad[1].abs().sum(), 0)
        self.assertGreater(logits.grad[0].abs().sum(), 0)

    def test_no_crossing_gaps_and_batch(self):
        import torch
        logits = torch.randn(2,3,3,requires_grad=True)
        y = torch.tensor([[2,1,2],[2,0,2]])
        loss = repeat_pair_loss(torch, logits, y)
        self.assertEqual(loss.item(),0)
        loss.backward()
        self.assertEqual(logits.grad.abs().sum(),0)

    def test_four_frames_require_uninterrupted_label(self):
        import torch
        logits = torch.zeros(1,3,6,requires_grad=True)
        y = torch.tensor([[2,2,2,0,2,2]])
        self.assertEqual(repeat_pair_loss(torch,logits,y,4).item(),0)
        y[0,3] = 2
        torch.testing.assert_close(repeat_pair_loss(torch,logits,y,4),torch.tensor(3.).log())

    def test_dip_bounds_and_mask(self):
        import torch
        envelope = torch.ones(8000)
        labels = -torch.ones(20,4)
        dip_repeat(torch,envelope[400:6800],labels,1)
        self.assertTrue(envelope.eq(1).all())
        labels[0,1] = labels[-1,3] = 1.
        for j in (1,3):
            dip_repeat(torch,envelope[400:6800],labels,j)
        self.assertTrue(envelope[:400].eq(1).all())
        self.assertTrue(envelope[6800:].eq(1).all())
        self.assertAlmostEqual(float(envelope[560]),.15)
        self.assertAlmostEqual(float(envelope[6640]),.15)
        self.assertEqual(float(envelope[3500]),1.)
