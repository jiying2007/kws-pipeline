import unittest,torch
from affine_projected import project_affine
class Tests(unittest.TestCase):
 def test_slack_and_inward(self):
  d=torch.tensor([1.,1.,1.]);a=torch.tensor([1.,0.,0.]);b=torch.tensor([0.,1.,0.]);c=torch.tensor([0.,0.,1.]);z=project_affine(d,[a,b,c],[.5,-.2,2.]);torch.testing.assert_close(z,torch.tensor([.5,-.2,1.]))
 def test_incompatible(self):
  a=torch.tensor([1.,0.]);self.assertIsNone(project_affine(a,[a,-a],[-.1,-.1]))
 def test_degenerate(self):
  a=torch.tensor([1.,0.]);torch.testing.assert_close(project_affine(a,[a,a],[.2,.3]),torch.tensor([.2,0.]))
if __name__=='__main__':unittest.main()
