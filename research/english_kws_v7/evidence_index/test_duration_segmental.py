import itertools, unittest
import numpy as np
try:
    import torch
except ImportError:
    torch=None
if torch is not None:
    from duration_segmental import scores,nll,viterbi,count_logposterior
    from segmental_readout import segmental_nll,segmental_viterbi
@unittest.skipIf(torch is None,"torch required")
class TestDuration(unittest.TestCase):
    def test_exact(self):
        x=torch.tensor([[[.1,-.2,.3]],[[.6,.1,-.4]],[[.2,-.7,.5]]],dtype=torch.double)
        d=torch.tensor([[.1,.8],[-.5,.1]],dtype=torch.double,requires_grad=True)
        s=scores(x,d).detach().numpy()
        paths=[]
        def walk(t,seq,val):
            if t==3:paths.append((seq,val));return
            for dur in range(1,min(2,3-t)+1):
                for c in range(3):walk(t+dur,seq+((c,) if c else ()),val+s[t+dur-1,dur-1,0,c])
        walk(0,(),0)
        for ref in [(),(1,),(1,1),(2,1)]:
            expected=np.logaddexp.reduce([v for _,v in paths])-np.logaddexp.reduce([v for r,v in paths if r==ref])
            y=nll(x,torch.tensor([3]),torch.tensor([ref],dtype=torch.long),torch.tensor([len(ref)]),d)
            self.assertAlmostEqual(float(y.detach()),expected,places=10)
        lp=count_logposterior(x[:,0],d.detach());norm=np.logaddexp.reduce([v for _,v in paths])
        for k in range(4):self.assertAlmostEqual(float(lp[k]),np.logaddexp.reduce([v for r,v in paths if len(r)==k])-norm,places=10)
        pred,_=viterbi(x[:,0],d.detach());self.assertEqual(tuple(pred),max(paths,key=lambda z:z[1])[0])
        pred,_=viterbi(x[:,0],d.detach(),2);self.assertEqual(tuple(pred),max([z for z in paths if len(z[0])==2],key=lambda z:z[1])[0])
    def test_uniform_and_padding_gradient(self):
        torch.manual_seed(7)
        x=torch.randn(6,2,4,dtype=torch.double,requires_grad=True)
        d=torch.zeros((2,3),dtype=torch.double,requires_grad=True)
        l=torch.tensor([6,4]);labels=torch.tensor([[1,1,2],[2,1,0]]);k=torch.tensor([3,2])
        y=nll(x,l,labels,k,d);old=segmental_nll(x,l,labels,k,3)
        self.assertTrue(torch.allclose(y,old,atol=1e-9))
        y.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(d.grad).all())
        self.assertEqual(float(x.grad[4:,1].abs().max()),0)
        pred,_=viterbi(x.detach()[:,0],d.detach());self.assertEqual(pred,segmental_viterbi(x.detach()[:,0],3)[0])
    def test_invalid(self):
        with self.assertRaises(ValueError):viterbi(np.zeros((2,3)),np.zeros((2,2)),3)
        with self.assertRaises(ValueError):nll(torch.zeros(2,1,3),torch.tensor([2]),torch.tensor([[0]]),torch.tensor([1]),torch.zeros(2,2))
if __name__=='__main__':unittest.main()
