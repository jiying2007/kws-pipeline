import itertools,unittest
import numpy as np
from ctc_sequence_risk import *
from numpy_native_trainability import logsoftmax
class Tests(unittest.TestCase):
 def test_exact_rescore(self):
  p=logsoftmax(np.random.default_rng(1).normal(size=(4,3)))
  z={}
  for path in itertools.product(range(3),repeat=4):
   y=tuple(k for i,k in enumerate(path)if k and(i==0 or path[i-1]!=k));z[y]=z.get(y,0)+np.exp(sum(p[i,k]for i,k in enumerate(path)))
  hs,a,w,mass=rescored(p,nbest(p,100));self.assertAlmostEqual(mass,0.,places=11);self.assertEqual(set(hs),set(z))
  for y,v in zip(hs,w):self.assertAlmostEqual(v,z[y],places=12)
 def test_gradient(self):
  x=np.random.default_rng(3).normal(size=(4,3));h=[(),(1,),(1,1),(2,),(1,2),(2,1)];r=[(1,1),(1,2)]
  for mode in ('edit','exact'):
   loss,g,m=finite_risk_gradient(logsoftmax(x),h,r,mode)
   for i,j in itertools.product(range(4),range(3)):
    a=x.copy();b=x.copy();a[i,j]+=1e-5;b[i,j]-=1e-5
    v=finite_risk_gradient(logsoftmax(a),h,r,mode)[0];u=finite_risk_gradient(logsoftmax(b),h,r,mode)[0]
    self.assertAlmostEqual((v-u)/2e-5,g[i,j],places=7)
   np.testing.assert_allclose(g.sum(1),0,atol=1e-9)
 def test_empty_and_repeat(self):
  p=np.full((2,3),-np.log(3));self.assertAlmostEqual(log_mass(p,()),-2*np.log(3))
  self.assertEqual(log_mass(p,(1,1)),-np.inf)
  self.assertEqual(edit_ops([1,3],[1,2,3]),(0,1,0))
  self.assertEqual(edit_ops([1,2,3],[1,3]),(0,0,1))
  self.assertEqual(edit_ops([1,4],[1,3]),(1,0,0))
 def test_invalid(self):
  p=np.full((3,3),-np.log(3))
  for h in ([(1,),(1,)],[(2,)]):
   with self.assertRaises(ValueError):finite_risk_gradient(p,h,[(1,)])
 def test_open_mbr(self):
  p=logsoftmax(np.random.default_rng(9).normal(size=(4,3)));z=decode_open(p,32)
  self.assertIn(z['map'],z['hypotheses']);self.assertIn(z['mbr'],z['hypotheses'])
  cost=lambda y:sum(w*sum(edit_ops(y,x))for x,w in zip(z['hypotheses'],z['posterior']))
  self.assertLessEqual(cost(z['mbr']),cost(z['map'])+1e-12)
 def test_one_edit_partition(self):
  p=logsoftmax(np.random.default_rng(5).normal(size=(4,3)));refs=[(1,),(1,2)]
  r=one_edit_partition(p,refs);mass={k:0. for k in r}
  for a in itertools.product(range(3),repeat=4):
   y=tuple(x for i,x in enumerate(a)if x and(i==0 or a[i-1]!=x));d=min(edit_distance(y,z)for z in refs)
   if d==0:k='exact'
   elif d!=1:k='rest'
   else:
    t=set('insert' if len(y)>len(z)else 'delete'if len(y)<len(z)else 'substitute' for z in refs if edit_distance(y,z)==1)
    k=next(iter(t))if len(t)==1 else 'ambiguous'
   mass[k]+=float(np.exp(sum(p[i,x]for i,x in enumerate(a))))
  for k,v in mass.items():self.assertAlmostEqual(v,r[k]['prob'],places=11)
  self.assertAlmostEqual(sum(v['prob']for v in r.values()),1.,places=11)
 def test_batched_mass(self):
  p=logsoftmax(np.random.default_rng(7).normal(size=(4,3)));ys=[(1,1),(1,2),(2,1)]
  np.testing.assert_allclose(batched_log_mass(p,ys),[log_mass(p,y)for y in ys],atol=1e-12)
 def test_sampled_risk_expectation(self):
  x=np.array([[.3,-.2],[.1,.4]]);p=logsoftmax(x);ref=[(1,)]
  paths=list(itertools.product(range(2),repeat=2));prob=[np.exp(sum(p[i,k]for i,k in enumerate(a)))for a in paths];g=np.zeros_like(p)
  for a,b in itertools.product(range(len(paths)),repeat=2):
   _,d=sampled_path_risk_gradient(p,np.array([paths[a],paths[b]]),ref);g+=prob[a]*prob[b]*d
  # In this two-class case only the all-blank path has edit error 1.
  exact=np.exp(p[:,0].sum());expected=-exact*np.exp(p);expected[:,0]+=exact
  np.testing.assert_allclose(g,expected,atol=1e-12)
 def test_sampling_bounds(self):
  p=logsoftmax(np.random.default_rng(5).normal(size=(4,3)))
  a=sample_ctc_paths(p,64,np.random.default_rng(8))
  self.assertEqual(a.shape,(64,4));self.assertTrue(np.all((a>=0)&(a<3)))
  _,g=sampled_path_risk_gradient(p,a,[(1,2)])
  np.testing.assert_allclose(g.sum(1),0,atol=1e-12)
if __name__=='__main__':unittest.main()
