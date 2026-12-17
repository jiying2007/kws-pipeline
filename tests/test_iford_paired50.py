import importlib.util
import unittest

RESEARCH = all(importlib.util.find_spec(m) for m in ("torch","numpy"))
if RESEARCH:
    from tools.codex_assets.iford_paired50 import torch, quant, pair_index, tp, forward


@unittest.skipUnless(RESEARCH, "research environment")
class PairedTraining(unittest.TestCase):
    def test_index_across_views(self):
        x = torch.ones(32,6,136)
        x[::2,-2] = 0
        sim = x[:8].clone()
        self.assertEqual(pair_index(x,sim).tolist(),[0,1,2,3,16,17,18,19])
        sim[3,-2] = 0
        sim[2,-2] = 1
        with self.assertRaises(ValueError):
            pair_index(x,sim)

    def test_qat_per_row_and_gradient(self):
        w = torch.tensor([[0.,0.],[127.,.8],[-254.,1.6]],requires_grad=True)
        q = quant(w)
        torch.testing.assert_close(q,torch.tensor([[0.,0.],[127.,1.],[-254.,2.]]))
        q.sum().backward()
        torch.testing.assert_close(w.grad,torch.ones_like(w))

    def test_float_and_dequantized_parity(self):
        net = tp.Temporal()
        x = torch.randn(5,6,136)
        torch.testing.assert_close(forward(net,x,False)[0],net(x)[0])
        result = forward(net,x,True)[0]
        with torch.no_grad():
            for layer in (net.project,net.combine,net.output):
                layer.weight.copy_(quant(layer.weight))
        torch.testing.assert_close(result,net(x)[0])
