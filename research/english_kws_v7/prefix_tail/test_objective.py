import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataclasses,itertools,math,unittest
import torch
import torch.nn.functional as F
from objective import (Member,validate_quartets,minimum_ctc_frames,ctc_scores,
                                margin_from_scores,quartet_loss)
torch.set_num_threads(1)
def collapse(path,blank=0):
    return tuple(x for j,x in enumerate(path) if x!=blank and (j==0 or path[j-1]!=x))
def brute(logits,seq,t,blank=0):
    lp=logits[:t].log_softmax(-1); vals=[]
    for path in itertools.product(range(lp.shape[-1]),repeat=t):
        if collapse(path,blank)==tuple(seq):
            vals.append(sum(lp[j,x] for j,x in enumerate(path)))
    return torch.logsumexp(torch.stack(vals),0)/len(seq)
def digest(i):return f'{i:064x}'
def roster():
    q=tuple(Member(f'x{i}',digest(i+1),'source-a','group-a',digest(99),'TRAIN',r,'MERO')
            for i,r in enumerate(('HT','ST','HN','SN')))
    return q,{x.row_id:x for x in q}

class TestMargins(unittest.TestCase):
    def test_mean_shortcut_counterexamples(self):
        for values in ((2,2,0,0),(2,0,2,0),(2,2.25,-1,-1.25)):
            s=torch.tensor([values],dtype=torch.float64,requires_grad=True)
            z=margin_from_scores(s,margin=1.)
            self.assertGreaterEqual(float(((z.prefix_margin+z.tail_margin)/2).detach()),1.)
            self.assertFalse(bool(z.both_single_swap_pass[0]))
            self.assertGreater(float(z.loss.detach()),0)
            z.loss.backward()
            self.assertTrue(torch.isfinite(s.grad).all())
            self.assertGreater(float(s.grad.abs().sum()),0)
    def test_additive_conjunction_accepted(self):
        z=margin_from_scores(torch.tensor([[2.,1.,1.,0.]]),margin=1.0)
        self.assertTrue(bool(z.all_three_pass[0])); self.assertEqual(float(z.loss),0)
        self.assertEqual(float(z.interaction),0)
    def test_sn_not_allowed_to_hide_single_swap(self):
        z=margin_from_scores(torch.tensor([[2.,1.,1.,5.]]),margin=1.)
        self.assertTrue(z.both_single_swap_pass.item()); self.assertFalse(z.specificity_pass.item())
        self.assertFalse(z.all_three_pass.item()); self.assertGreater(z.loss.item(),0)
    def test_quartet_mean_cannot_hide_one_failing_row(self):
        z=margin_from_scores(torch.tensor([[9.,0.,0.,0.],[2.,2.,0.,0.]]),margin=1.)
        self.assertEqual(z.both_single_swap_pass.tolist(),[True,False])
        self.assertGreater(z.loss.item(),0)
    def test_margin_reject_invalid(self):
        for score,m in [(torch.zeros(0,4),1),(torch.tensor([[1.,float('nan'),0,0]]),1),(torch.zeros(1,4),0),(torch.zeros(1,4),float('inf'))]:
            with self.assertRaises(ValueError):margin_from_scores(score,margin=m)

class TestCTC(unittest.TestCase):
    def test_brute_force_and_gradient(self):
        torch.manual_seed(8)
        x=torch.randn(2,4,4,3,dtype=torch.float64,requires_grad=True)
        for seq in ((1,2),(1,1),(1,1,2)):
            l=torch.tensor([[4]*4,[4]*4])
            z=ctc_scores(x,l,seq)
            expected=torch.stack([torch.stack([brute(a,seq,4) for a in batch]) for batch in x])
            torch.testing.assert_close(z,expected,rtol=1e-12,atol=1e-12)
            grad=torch.autograd.grad(z.sum(),x,retain_graph=True)[0]
            alt=torch.autograd.grad(expected.sum(),x,retain_graph=True)[0]
            torch.testing.assert_close(grad,alt,rtol=1e-10,atol=1e-10)
    def test_repeat_impossible_zero_infinity_trap(self):
        seq=(1,1,2)
        self.assertEqual(minimum_ctc_frames(seq),4)
        lp=torch.zeros(3,1,3).log_softmax(-1); y=torch.tensor(seq)
        nll=F.ctc_loss(lp,y,torch.tensor([3]),torch.tensor([3]),reduction='none',zero_infinity=True)
        self.assertEqual(nll.item(),0.) # silent impossible loss is not a score
        raw=F.ctc_loss(lp,y,torch.tensor([3]),torch.tensor([3]),reduction='none',zero_infinity=False)
        self.assertTrue(torch.isinf(raw).item())
        with self.assertRaisesRegex(ValueError,'impossible'):ctc_scores(torch.zeros(1,4,3,3),torch.full((1,4),3),seq)
    def test_padding_no_effect_and_mask_zero_gradient(self):
        x=torch.randn(1,4,7,3,requires_grad=True)
        l=torch.full((1,4),4)
        a=ctc_scores(x,l,(1,2))
        y=x.detach().clone();y[:,:,4:]=50*torch.randn_like(y[:,:,4:])
        b=ctc_scores(y,l,(1,2))
        torch.testing.assert_close(a,b)
        a.sum().backward()
        self.assertTrue((x.grad[:,:,4:]==0).all())
    def test_invalid_metadata(self):
        x=torch.zeros(1,4,4,3)
        for l,seq in [(torch.tensor([[4,4,3,4]]),(1,2)),(torch.tensor([[5]*4]),(1,2)),(torch.tensor([[4.0]*4]),(1,2)),(torch.tensor([[4]*4]),(1,0)),(torch.tensor([[4]*4]),(1,3)),(torch.tensor([[4]*4]),())]:
            with self.assertRaises(ValueError):ctc_scores(x,l,seq)
        with self.assertRaises(ValueError):ctc_scores(x.half(),torch.full((1,4),4),(1,2))
        x[0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):ctc_scores(x,torch.full((1,4),4),(1,2))
    def test_nonzero_autograd(self):
        torch.manual_seed(91)
        logits=torch.nn.Parameter(torch.randn(2,4,5,3,dtype=torch.float64))
        z=quartet_loss(logits,torch.full((2,4),5),(1,2),margin=0.5)
        z.loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all()); self.assertGreater(logits.grad.abs().sum().item(),0)

class TestRoster(unittest.TestCase):
    def test_valid(self):
        q,a=roster();validate_quartets([q],admitted=a,detector="MERO",split="TRAIN")
    def test_role_row_source_split_detector_and_pcm_fail_closed(self):
        q,a=roster()
        for altered in (
            dataclasses.replace(q[0],role="ST"),
            dataclasses.replace(q[0],pcm_sha256=q[1].pcm_sha256),
            dataclasses.replace(q[0],source_component="source-b"),
            dataclasses.replace(q[0],augmentation_receipt=digest(87)),
            dataclasses.replace(q[0],split="DEV"),
            dataclasses.replace(q[0],detector="VOSEN"),
        ):
            qq=(altered,)+q[1:]; aa=dict(a,**{altered.row_id:altered})
            with self.assertRaises(ValueError):validate_quartets([qq],admitted=aa,detector='MERO',split='TRAIN')
        with self.assertRaises(ValueError):validate_quartets([q],admitted={},detector='MERO',split='TRAIN')
        with self.assertRaises(ValueError):validate_quartets([q,q],admitted=a,detector='MERO',split='TRAIN')
        with self.assertRaises(ValueError):validate_quartets([q],admitted=a,detector='MERO',split='LOCKED')
    def test_self_attestation_not_valid_correspondence(self):
        q,a=roster();bad=dataclasses.replace(q[0],pcm_sha256=digest(777))
        with self.assertRaises(ValueError):validate_quartets([(bad,)+q[1:]],admitted=a,detector='MERO',split='TRAIN')

if __name__=='__main__':unittest.main(verbosity=2)
