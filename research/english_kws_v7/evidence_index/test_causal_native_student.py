import unittest,torch
from causal_native_student import pack_four_frames,NativeStudent,masked_teacher_kl
class StudentTests(unittest.TestCase):
    def test_clock_and_partial(self):
        x=torch.arange(5*80).reshape(5,80).float()
        g=pack_four_frames(x)
        self.assertEqual(tuple(g.shape),(2,160))
        self.assertTrue(torch.equal(g[0],x[:4].reshape(4,40,2).mean(-1).flatten()))
        self.assertTrue(torch.equal(g[1,40:],torch.zeros(120)))
    def test_prefix_causality(self):
        torch.manual_seed(1);m=NativeStudent();x=torch.randn(1,7,160)
        a=m(x);b=m(x[:,:4])
        self.assertTrue(torch.allclose(a[:,:4],b,atol=1e-6,rtol=1e-6))
    def test_stream_parity_and_reset(self):
        torch.manual_seed(7);m=NativeStudent();x=torch.randn(2,13,160)
        whole=m(x);state=None;parts=[]
        for a,b in ((0,1),(1,5),(5,6),(6,13)):
            y,state=m.stream(x[:,a:b],state);parts.append(y)
        self.assertTrue(torch.allclose(whole,torch.cat(parts,1),atol=2e-6,rtol=1e-6))
        y,_=m.stream(x);self.assertTrue(torch.allclose(y,whole,atol=2e-6,rtol=1e-6))
    def test_masking_zero_gradient(self):
        x=torch.randn(2,4,75,requires_grad=True);logp=x.log_softmax(-1);target=torch.randn_like(x).log_softmax(-1)
        loss=masked_teacher_kl(logp,target,torch.tensor([2,4]));loss.backward()
        self.assertTrue(torch.equal(x.grad[0,2:],torch.zeros_like(x.grad[0,2:])))
        self.assertAlmostEqual(float(masked_teacher_kl(logp,logp.detach(),torch.tensor([2,4])).detach()),0,places=6)
if __name__=='__main__':unittest.main()
