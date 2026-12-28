import unittest,numpy as np
from joint_witness import joint_witness_loss
class JointWitnessTests(unittest.TestCase):
 def test_exact_same_interval(self):
  # Any-role highly positive at interval0 but role0 loses; role0 relative
  # wins interval1 but no background odds. Neither is a joint success.
  z=np.array([[[-8.,8.],[-4.,-10.]]])
  m=np.ones((1,2),bool)
  l,g,s=joint_witness_loss(z,[(0,m)],[],'hard')
  self.assertGreater(l,1.9);self.assertEqual(g[0,0,0],0);self.assertLess(g[0,1,0],0)
 def test_gradient_hard_soft(self):
  z=np.array([[[.2,-.4],[-np.inf,-np.inf]],[[.7,.6],[-.1,.2]]])
  pos=[(0,np.array([[False,False],[True,True]]))];neg=[np.array([[True,False],[False,False]])]
  for mode in ('hard','soft'):
   l,g,s=joint_witness_loss(z,pos,neg,mode)
   for i in zip(*np.where(np.isfinite(z))):
    a=z.copy();b=z.copy();a[i]+=1e-5;b[i]-=1e-5
    self.assertAlmostEqual(g[i],(joint_witness_loss(a,pos,neg,mode)[0]-joint_witness_loss(b,pos,neg,mode)[0])/2e-5,places=6)
 def test_missing_not_success(self):
  z=np.full((1,1,2),-np.inf);l,g,s=joint_witness_loss(z,[(0,np.ones((1,1),bool))],[np.ones((1,1),bool)])
  self.assertEqual(s['missing_pos'],1);self.assertEqual(s['missing_neg'],1);self.assertEqual(s['pos'],0)
