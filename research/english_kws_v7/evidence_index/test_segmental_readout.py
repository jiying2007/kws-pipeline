import itertools,math,unittest,numpy as np
try:
 import torch
except ImportError:torch=None
if torch is not None:from segmental_readout import segmental_nll,segmental_viterbi,length_partition,segmental_prefix_beam
@unittest.skipIf(torch is None,'torch required')
class SegmentTests(unittest.TestCase):
 def brute(self,x,D):
  T,C=x.shape;z={}
  def rec(t,seq,score):
   if t==T:z[seq]=np.logaddexp(z.get(seq,-np.inf),score);return
   for n in range(1,min(D,T-t)+1):
    a=x[t:t+n].mean(0);lp=a-np.logaddexp.reduce(a)-math.log(D)
    for c in range(C):rec(t+n,seq+((c,) if c else ()),score+lp[c])
  rec(0,(),0.);return z
 def test_exact_and_grad(self):
  rng=np.random.default_rng(5);x=rng.normal(size=(4,3));z=self.brute(x,3);norm=np.logaddexp.reduce(list(z.values()))
  for seq in [(1,),(2,1),(1,1),(1,2,1)]:
   t=torch.tensor(x[:,None,:],requires_grad=True,dtype=torch.double);a=segmental_nll(t,torch.tensor([4]),torch.tensor([seq]),torch.tensor([len(seq)]),3)
   self.assertAlmostEqual(float(a.detach()),float(norm-z[seq]),places=10);a.sum().backward();self.assertTrue(torch.isfinite(t.grad).all())
  self.assertAlmostEqual(norm,length_partition(4,3)[4],places=11)
 def test_padding_repeats(self):
  x=torch.randn(5,2,3,dtype=torch.double,requires_grad=True);l=torch.tensor([5,2]);lab=torch.tensor([[1,2,1],[1,1,0]]);ln=torch.tensor([3,2])
  a=segmental_nll(x,l,lab,ln,2);self.assertTrue(torch.isfinite(a).all());a.sum().backward();self.assertTrue((x.grad[2:,1]==0).all())
  with self.assertRaises(ValueError):segmental_nll(x,torch.tensor([5,1]),lab,ln,2)
 def test_viterbi_exact_partition(self):
  x=np.array([[0.,5.],[0.,5.]])
  seq,score,segments=segmental_viterbi(x,1);self.assertEqual(seq,[1,1]);self.assertEqual(segments,[(0,1,1),(1,2,1)])
  self.assertAlmostEqual(score,2*(5-np.logaddexp(0.,5.)),places=10)
 def test_beam_exhaustive(self):
  rng=np.random.default_rng(12);x=rng.normal(size=(3,3));z=self.brute(x,2);norm=np.logaddexp.reduce(list(z.values()));b=dict(segmental_prefix_beam(x,2,beam=100))
  self.assertEqual(b.keys(),z.keys())
  for k in z:self.assertAlmostEqual(b[k],z[k]-norm,places=10)
  for k,v in segmental_prefix_beam(x,2,beam=2):self.assertLessEqual(v,z[k]-norm+1e-10)
if __name__=='__main__':unittest.main()
