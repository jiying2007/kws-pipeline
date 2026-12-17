import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.codex_assets.iford_teacher import align
from tools.codex_assets.iford_teacher_check import select, SUITES


class TeacherTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"),"research numpy")
    def test_repeat_and_global_optimum(self):
        import numpy as np
        x = np.zeros((14,4))
        x[[1,8],0] = [.7,.99]
        x[[1,8],2] = [.7,.99]
        x[[4,12],1] = [.5,.95]
        x[[4,12],3] = [.5,.95]
        self.assertEqual(align(x),[1,4,8,12])
        with self.assertRaises(ValueError):
            align(x[:5])
        x[4,2] = np.nan
        with self.assertRaises(ValueError):
            align(x)

    def test_budget_without_positive_tuning(self):
        curves = {k:{str(i):dict(false_events=13) for i in range(30,100)} for k in SUITES}
        self.assertIsNone(select(curves))
        curves["transfer"]["49"]["false_events"] = 12
        curves["transfer"]["50"]["false_events"] = 0
        self.assertEqual(select(curves),49)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("onnxruntime"),
                         "research runtime")
    def test_mixed_lowering(self):
        import torch
        from tools.codex_assets.iford_word_ipu import lower, cached, HISTORY
        from tools.codex_assets.iford_factorial import backbone
        from tools.codex_assets.npu_ptq import session
        torch.set_num_threads(1)
        torch.manual_seed(31)
        with torch.no_grad():
            m = backbone(torch,"mixed").eval()
            f,h = torch.randn(1,32,2),torch.randn(1,64,HISTORY)
            actual = session(lower(torch,m)).run(None,dict(features=f.numpy()[:,:,None],
                                                          history=h.numpy()[:,:,None]))
            for x,y in zip(cached(torch,m)(f,h),actual):
                torch.testing.assert_close(x,torch.from_numpy(y[:,:,0]))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"research torch")
    def test_qat_export_removes_observers(self):
        import torch
        from tools.codex_assets.iford_factorial import backbone, fake_quantize, HISTORY
        torch.set_num_threads(1)
        net = backbone(torch,"mixed")
        keys = set(net.state_dict())
        weights = list(net.parameters())
        restore = fake_quantize(torch,net)
        net(torch.randn(2,32,HISTORY+2)).sum().backward()
        self.assertTrue(all(x.grad is not None for x in weights))
        restore()
        self.assertEqual(keys,set(net.state_dict()))
        self.assertEqual(set(map(id,weights)),set(map(id,net.parameters())))


if __name__=="__main__":
    unittest.main()
