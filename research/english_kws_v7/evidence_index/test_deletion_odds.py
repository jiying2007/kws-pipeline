import unittest,numpy as np,itertools
from deletion_odds import batch_mass,deletion_features,contrast_loss
from numpy_native_trainability import ctc_loss_gradient,logsoftmax
class DeletionOddsTest(unittest.TestCase):
 def test_exact_enumeration(self):
  x=logsoftmax(np.random.default_rng(12).normal(size=(5,4,3)))
  for q in ((),(1,),(1,1),(1,2)):
   want=[]
   for r in x:
    paths=[a for a in itertools.product(range(3),repeat=4) if tuple(k for i,k in enumerate(a)if k and(i==0 or a[i-1]!=k))==q]
    want.append(np.logaddexp.reduce([sum(r[i,k]for i,k in enumerate(a))for a in paths]))
   np.testing.assert_allclose(batch_mass(x,q),want,atol=1e-12)
 def test_duplicate_deletion(self):
  x=logsoftmax(np.random.default_rng(6).normal(size=(3,7,4)))
  f=deletion_features(x,(1,1,2));base=batch_mass(x,(1,1,2));a=np.stack([batch_mass(x,(1,2)),batch_mass(x,(1,1))],1)
  np.testing.assert_allclose(f[:,3],base-np.logaddexp.reduce(a,1))
 def test_gradient(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(5,4))
  for y in (True,False):
   v,g,s=contrast_loss(logsoftmax(x),(1,2,3),1,y,ctc_loss_gradient)
   for k in range(x.size):
    a=x.copy();b=x.copy();a.flat[k]+=1e-6;b.flat[k]-=1e-6
    dd=(contrast_loss(logsoftmax(a),(1,2,3),1,y,ctc_loss_gradient)[0]-contrast_loss(logsoftmax(b),(1,2,3),1,y,ctc_loss_gradient)[0])/2e-6
    self.assertAlmostEqual(dd,g.flat[k],places=6)
 def test_unreachable(self):
  self.assertIsNone(deletion_features(np.zeros((1,2,4)),(1,1)))
