import unittest,itertools
import numpy as np
from ctc_transition import *
def brute(p,y):
 n=len(p);z=0.;w=np.zeros((n,len(y)))
 for a in itertools.product(range(p.shape[1]),repeat=n):
  out=[];starts=[]
  for t,x in enumerate(a):
   if x and (t==0 or a[t-1]!=x):out.append(x);starts.append(t)
  if out!=list(y):continue
  m=float(np.exp(sum(p[t,x] for t,x in enumerate(a))));z+=m
  for j,t in enumerate(starts):w[t,j]+=m
 return np.log(z),w/z
class Tests(unittest.TestCase):
 def test_brute(self):
  rng=np.random.default_rng(8)
  for T,y in ((4,[1,2]),(4,[1,1]),(3,[1]),(4,[2,1,2])):
   x=rng.random((T,3));p=np.log(x/x.sum(1,keepdims=True))
   a,w=entry_marginals(p,y);b,v=brute(p,y)
   self.assertAlmostEqual(a,b,places=12);np.testing.assert_allclose(w,v,atol=1e-12)
 def test_repeated_unreachable(self):
  p=np.full((2,3),-np.log(3));s,w=entry_marginals(p,[1,1]);self.assertEqual(s,-np.inf);self.assertIsNone(w)
 def test_mixture(self):
  p=np.full((2,3),-np.log(3));s,w=contract_entries(p,[[1,2],[1,1]])
  self.assertEqual(len(w),1);self.assertEqual(w[0][1],1.);self.assertAlmostEqual(s, -2*np.log(3)-np.log(2))
 def test_context(self):
  x=np.arange(4.)[:,None]
  np.testing.assert_allclose(transition_features(x),[[0,.5,1],[0,1.5,1],[.5,2.5,1],[1.5,3,1]])
  np.testing.assert_allclose(transition_features(x,'center'),np.c_[x,x,np.ones(4)])
 def test_invalid(self):
  with self.assertRaises(ValueError):entry_marginals(np.zeros((2,3)),[1])
  with self.assertRaises(ValueError):contract_entries(np.full((2,3),-np.log(3)),[[1],[1]])
  with self.assertRaises(ValueError):transition_features([[float('nan')]])
 def test_gap_brute(self):
  from endpoint_contract import GapEndpointBank
  rng=np.random.default_rng(19)
  for gap,y in ((0,[1,2]),(1,[1,1]),(2,[2,1,2]),(1,[1])):
   x=rng.random((5,3));p=np.log(x/x.sum(1,keepdims=True));z=0.;w=np.zeros((5,len(y)))
   for a in itertools.product(range(3),repeat=5):
    if not a[0] or not a[-1]:continue
    runs=[len(list(v))for k,v in itertools.groupby(a)if k==0]
    if runs and max(runs)>gap:continue
    out=[];starts=[]
    for t,k in enumerate(a):
     if k and (t==0 or a[t-1]!=k):out.append(k);starts.append(t)
    if out!=y:continue
    q=float(np.exp(sum(p[t,k]for t,k in enumerate(a))));z+=q
    for j,t in enumerate(starts):w[t,j]+=q
   a,b=gap_entry_marginals(p,y,gap);self.assertAlmostEqual(a,np.log(z),places=12);np.testing.assert_allclose(b,w/z,atol=1e-12)
   bank=GapEndpointBank({'x':[y]},3,5,gap)
   for t in p:v=bank.push(t)
   self.assertAlmostEqual(a,v['x'][4],places=12)
 def test_gap_contract(self):
  p=np.full((2,3),-np.log(3));a,b=gap_contract_entries(p,[[1,2],[2,2]],1)
  self.assertAlmostEqual(a,-2*np.log(3)-np.log(2));self.assertEqual(len(b),1)
 def test_sufficient_feature(self):
  p=np.full((4,3),-np.log(3));_,v=gap_contract_entries(p,[[1,2],[2,1]],1)
  X=np.arange(12).reshape(4,3);f=expected_edge_features(X,v,3)
  self.assertEqual(f.shape,(3,6));self.assertTrue(np.allclose(f[:,0],0));self.assertTrue(np.allclose(f[:,3],0))
  with self.assertRaises(ValueError):expected_edge_features(X,v,3,[1,1,0,1,1,1])
 def test_ridge(self):
  X=np.array([[1.,2,3],[2,0,1],[1,1,0]]);y=np.array([1.,0,2]);w,l=ridge_pair_difference(X,y)
  np.testing.assert_allclose(w,np.linalg.solve(X.T@X+l*np.eye(3),X.T@y),atol=1e-12)
  with self.assertRaises(ValueError):ridge_pair_difference(np.zeros((2,2)),np.ones(2))
if __name__=='__main__':unittest.main()
