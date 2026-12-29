import unittest,itertools,numpy as np
from conditional_state_locator import endpoint_states,legal_project,state_path_loss,state_energies,context_design
from phone_state_contrast import endpoint_state
from numpy_native_trainability import logsoftmax
class TestConditionalStateLocator(unittest.TestCase):
 def test_exact_repeat_and_gradient(self):
  rng=np.random.default_rng(2);p=logsoftmax(rng.normal(size=(7,4)));y=[1,1,2];lab,d=context_design(y,4)
  z,q=endpoint_states(p[:,lab],y);m,v=endpoint_state(p,y);self.assertAlmostEqual(z,m);np.testing.assert_allclose(q[:,::2],v)
  t=legal_project(rng.uniform(size=q.shape),y);f,g=state_path_loss(p[:,lab],y,t);a=rng.normal(size=q.shape)
  num=(state_path_loss(p[:,lab]+1e-5*a,y,t)[0]-state_path_loss(p[:,lab]-1e-5*a,y,t)[0])/2e-5
  self.assertAlmostEqual(num,float(np.sum(a*g)),places=8)
  np.testing.assert_allclose(q.sum(1),1);self.assertAlmostEqual(q[0,0],1)
 def test_no_future_and_zero_residual(self):
  p=logsoftmax(np.random.default_rng(4).normal(size=(9,6)));h=np.ones((9,5));w=np.zeros((5,21));y=[2,3,4]
  lab,_=context_design(y,6);np.testing.assert_array_equal(state_energies(p,h,y,w),p[:,lab])
  self.assertRaises(ValueError,endpoint_states,np.zeros((2,3)),[2,2])
 def test_projection(self):
  q=np.zeros((7,5));q[:,4]=1;t=legal_project(q,[1,2,3]);self.assertAlmostEqual(t[0,0],1);self.assertAlmostEqual(t[-1,-1],1);np.testing.assert_allclose(t.sum(1),1)
 def test_equal_branches(self):
  from conditional_state_locator import equal_branch_state
  rng=np.random.default_rng(4);a=rng.normal(size=(7,5));b=rng.normal(size=(7,5));y=[1,2,3];z=[1,4,3]
  w=equal_branch_state(a,b,y,z,1);q=equal_branch_state(b,a,z,y,1)
  np.testing.assert_allclose(w,q,atol=1e-14);self.assertAlmostEqual(w.sum(),1)
  self.assertRaises(ValueError,equal_branch_state,a,b,y,[2,4,3],1)
