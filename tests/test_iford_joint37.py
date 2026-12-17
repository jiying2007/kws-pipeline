import importlib.util
import unittest

from tools.codex_assets.iford_factorial import add_speech, repeat_pair_loss
from tools.codex_assets.iford_joint37 import proposals
from tools.codex_assets.iford_gate35 import propose, decide


class JointTest(unittest.TestCase):
    def test_primary_preserved(self):
        primary = [[12,1,.6],[15,1,.9],[42,2,.56],[50,2,.7]]
        extra = [[i,2,.3] for i in range(100)]
        rows = list(proposals(primary, extra))
        self.assertEqual([r for r in rows if r[3]>=0],list(propose(primary,.5,6)))
        self.assertEqual(rows[0], (6,12,1,.9))

    def test_rescue_never_direct(self):
        rescue, = proposals([],[[1,1,.99],[2,1,1.]])
        self.assertEqual(decide([(*rescue,.59)],[.5,.7]),[])
        self.assertEqual(decide([(*rescue,.6)],[.5,.7]),[[6,1]])


@unittest.skipUnless(importlib.util.find_spec("torch"),"research environment required")
class TrainingTest(unittest.TestCase):
    def test_snr_and_silence(self):
        import torch
        x = torch.tensor([.5,0.,0.])
        y = torch.tensor([0.,.3,0.])
        torch.testing.assert_close(add_speech(x,y,20),torch.tensor([.5,.05,0.]))
        torch.testing.assert_close(add_speech(x,0*y,5),x)
        torch.testing.assert_close(add_speech(0*x,y,5),0*x)
        with self.assertRaises(ValueError):
            add_speech(x,y[:1],10)

    def test_word_one_only(self):
        import torch
        logits = torch.zeros(1,3,4,requires_grad=True)
        y = torch.tensor([[1,1,2,2]])
        loss = repeat_pair_loss(torch,logits,y,word=1)
        loss.backward()
        self.assertTrue((logits.grad[0,1,:2]<0).all())
        self.assertEqual(logits.grad[:,:,2:].abs().sum(),0)
