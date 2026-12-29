import ast
import sys
import unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import torch
import torch.nn.functional as F
from paired_loss import paired_loss

torch.set_num_threads(1)

def old_formula(x,lengths):
    # Independent mirror of the pinned upstream legacy per-item formula.
    vals=[]
    for i,batch in enumerate(x):
        buf=[]
        for j,z in enumerate(batch):
            t=int(lengths[i,j]); lp=z[:t].log_softmax(-1)
            p=F.ctc_loss(lp.unsqueeze(1),torch.tensor([1,2,3]),torch.tensor([t]),torch.tensor([3]),
                         blank=0,reduction="none",zero_infinity=False)[0]/t
            blank=-lp[:,0].mean(); m=blank-p
            b=(p+F.softplus(0.5-4*m)) if j==0 else (0.35*blank+F.softplus(0.5+4*m))
            buf.append(b)
        vals.append((buf[0]+torch.stack(buf[1:]).mean())/2)
    return torch.stack(vals).mean()

class TestPairedLoss(unittest.TestCase):
    def test_finite_logits_with_overflowing_log_probabilities_are_rejected(self):
        logits = torch.full((1, 4, 3, 4), -1.7e308, dtype=torch.float64)
        for frame, token in enumerate((1, 2, 3)):
            logits[:, :, frame, 0] = 1.7e308
            logits[:, :, frame, token] = 1.7e308
        logits.requires_grad_()
        lengths = torch.full((1, 4), 3)
        for arm, weight in (("baseline", 0), ("auxiliary", 0.25)):
            with self.subTest(arm=arm):
                with self.assertRaisesRegex(ValueError, "nonfinite CTC log probabilities"):
                    paired_loss(logits, lengths, arm=arm, auxiliary_weight=weight, margin=0.5)

    def test_primary_matches_original_formula_and_gradient(self):
        torch.manual_seed(74)
        x=torch.randn(2,4,9,4,dtype=torch.float64,requires_grad=True)
        l=torch.tensor([[8]*4,[7]*4])
        old=old_formula(x,l)
        new=paired_loss(x,l,arm="baseline",auxiliary_weight=0,margin=1.)
        torch.testing.assert_close(old,new.total,rtol=1e-12,atol=1e-12)
        a=torch.autograd.grad(old,x,retain_graph=True)[0]
        b=torch.autograd.grad(new.total,x)[0]
        torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
    def test_auxiliary_weight_zero_same_value_and_gradient(self):
        torch.manual_seed(75);x=torch.randn(1,4,7,4,requires_grad=True)
        l=torch.full((1,4),7)
        z=paired_loss(x,l,arm="baseline",auxiliary_weight=0,margin=.8)
        y=paired_loss(x,l,arm="auxiliary",auxiliary_weight=0,margin=.8)
        self.assertTrue(torch.equal(z.total,y.total))
        self.assertTrue(torch.equal(torch.autograd.grad(z.total,x,retain_graph=True)[0],torch.autograd.grad(y.total,x)[0]))
    def test_nonzero_weight_same_primary_changed_gradient(self):
        torch.manual_seed(77);x=torch.randn(1,4,7,4,requires_grad=True)
        l=torch.full((1,4),7)
        z=paired_loss(x,l,arm="baseline",auxiliary_weight=0,margin=1.)
        y=paired_loss(x,l,arm="auxiliary",auxiliary_weight=.25,margin=1.)
        self.assertTrue(torch.equal(z.primary,y.primary))
        self.assertGreater(y.total.item(),z.total.item())
        a=torch.autograd.grad(z.total,x,retain_graph=True)[0]
        b=torch.autograd.grad(y.total,x)[0]
        self.assertTrue(torch.isfinite(b).all())
        self.assertFalse(torch.equal(a,b))
    def test_invalid_arm_and_logits(self):
        l=torch.full((1,4),5);x=torch.zeros(1,4,5,4)
        for a,w in [("x",0),("baseline",.1),("auxiliary",-1),("auxiliary",float('nan'))]:
            with self.assertRaises(ValueError):paired_loss(x,l,arm=a,auxiliary_weight=w,margin=1.)
        with self.assertRaises(ValueError):paired_loss(torch.zeros(1,4,5,26),l,arm="baseline",auxiliary_weight=0,margin=1.)
    def test_same_registered_length(self):
        with self.assertRaises(ValueError):
            paired_loss(torch.zeros(1,4,7,4),torch.tensor([[7,7,6,7]]),arm="auxiliary",auxiliary_weight=.1,margin=1.)

if __name__=="__main__":unittest.main(verbosity=2)
