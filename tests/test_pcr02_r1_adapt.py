import unittest
from tools.codex_assets import pcr02_r1_adapt as study

try:
    import torch
except ImportError:
    torch = None


class AdaptTest(unittest.TestCase):
    def test_pair(self):
        self.assertEqual(study.compare(2, [2], [2, 2])["loss"], 1)
        self.assertEqual(study.compare(1, [2], [1])["gain"], 1)
        self.assertEqual(study.compare(0, [], [1, 2])["added"], 1)
        self.assertEqual(study.compare(0, [2], [1])["added"], 0)
        self.assertEqual(study.compare(0, [1], [])["removed"], 1)

    def test_padding(self):
        self.assertEqual(study.padded(b"AB", 29), bytes(629 * 32) + b"AB" + bytes(8000))

    @unittest.skipUnless(torch, "optional PyTorch study")
    def test_ctc_collapse(self):
        scores = torch.arange(72, dtype=torch.float64).reshape(9, 1, 8).sin().requires_grad_()
        merged = torch.cat((scores[:, :, :5], scores[:, :, 5:].logsumexp(2, keepdim=True)), 2)
        for target in study.LABELS.values():
            def loss(x):
                return torch.nn.functional.ctc_loss(x.log_softmax(2), torch.tensor(target),
                                                    (9,), (len(target),))
            a, b = loss(scores), loss(merged)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(torch.autograd.grad(a, scores, retain_graph=True)[0],
                                       torch.autograd.grad(b, scores, retain_graph=True)[0])
