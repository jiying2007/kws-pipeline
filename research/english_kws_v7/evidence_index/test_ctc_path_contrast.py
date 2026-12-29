import itertools, unittest, numpy as np
from ctc_path_contrast import normalize,exact_states,one_token_contrast,optional_leading_boundary_logmass
def collapse(a):
 return tuple(x for i,x in enumerate(a)if x and (i==0 or x!=a[i-1]))
class CTCPathContrastTests(unittest.TestCase):
 def test_exhaustive(self):
  p=np.array([[.2,.5,.3],[.5,.3,.2],[.15,.4,.45],[.3,.5,.2]])
  for q in ((1,),(2,),(1,1),(1,2),(2,1)):
   z,o=exact_states(np.log(p),q);total=sum(np.prod([p[i,x]for i,x in enumerate(a)])for a in itertools.product(range(3),repeat=4)if collapse(a)==q)
   self.assertAlmostEqual(np.exp(z),total,places=12);np.testing.assert_allclose(o.sum(1),1,atol=1e-12)
 def test_symmetric(self):
  a=np.log(np.array([[.1,.8,.1],[.8,.1,.1],[.1,.2,.7]]))
  x=one_token_contrast(a,(1,1),(1,2));y=one_token_contrast(a,(1,2),(1,1))
  self.assertAlmostEqual(x['local_symmetric'],-y['local_symmetric']);self.assertAlmostEqual(x['sequence_margin'],-y['sequence_margin']);self.assertFalse(x['same_topology'])
 def test_missing_and_invalid(self):
  self.assertIsNone(exact_states([[0.,1.,2.]],(1,1))[1])
  with self.assertRaises(ValueError):exact_states([[0.,1.,2.]],(0,))
  with self.assertRaises(ValueError):one_token_contrast([[0.,1.,2.]],(1,),(1,2))
 def test_invariant_shift(self):
  x=np.array([[0.,1.,2.],[1.,2.,3.]])
  self.assertAlmostEqual(exact_states(x,(1,))[0],exact_states(x+np.array([[10.],[-5.]]),(1,))[0])

 def test_boundary_disjoint(self):
  p=np.array([[.2,.5,.3],[.5,.3,.2],[.15,.4,.45]])
  a=optional_leading_boundary_logmass(np.log(p),(1,),2)
  v=sum(np.prod([p[i,x]for i,x in enumerate(z)])for z in itertools.product(range(3),repeat=3)if collapse(z)in ((1,),(2,1)))
  self.assertAlmostEqual(np.exp(a),v,places=12)
  with self.assertRaises(ValueError):optional_leading_boundary_logmass(np.log(p),(1,),1)
