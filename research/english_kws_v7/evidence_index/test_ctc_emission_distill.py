import unittest,importlib.util
HAS_TORCH=importlib.util.find_spec('torch') is not None
if HAS_TORCH:
 import torch
 from ctc_emission_distill import EmissionHead,frame_kl
@unittest.skipUnless(HAS_TORCH,'optional torch research dependency')
class EmissionDistillTests(unittest.TestCase):
 def test_factorized_identity_and_mask(self):
  torch.manual_seed(2);x=torch.randn(2,8,5,dtype=torch.float64,requires_grad=True);a=x.log_softmax(-1);mask=torch.ones((2,8),dtype=torch.bool);mask[0,5:]=False
  self.assertAlmostEqual(float(frame_kl(a,a.detach(),mask,True).detach()),0.,places=12)
  b=torch.randn_like(a).log_softmax(-1);y=frame_kl(a,b,mask,True)+frame_kl(a,b,mask,False);y.backward();self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue(torch.all(x.grad[0,5:]==0))
 def test_parameter_count(self):
  self.assertEqual(sum(x.numel()for x in EmissionHead().parameters()),132799)
  self.assertEqual(sum(x.numel()for x in EmissionHead(160,64).parameters()),43519)
if __name__=='__main__':unittest.main()
