import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","numpy")), "research environment")
class Gate55(unittest.TestCase):
    def test_preserve_pair_directions(self):
        from tools.codex_assets.iford_train55 import preserve_pairs,torch
        x = torch.tensor([[1.,2.],[-2.,-1.],[2.,3.]],requires_grad=True)
        old = torch.tensor([[0.,0.],[2.,3.],[0.,0.]])
        neg = torch.tensor([[True,True],[False,False],[True,False]])
        pos = torch.tensor([[False,False],[True,True],[False,True]])
        preserve_pairs(x,old,neg,pos).backward()
        self.assertGreater(x.grad[0,0],0.)
        self.assertLess(x.grad[1,0],0.)
        self.assertFalse(x.grad[2].any())

    def test_c_pairs(self):
        import ctypes
        import subprocess
        import tempfile
        from pathlib import Path
        from tools.codex_assets.iford_eval55 import split_pairs,torch,np,replay
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp)/"pair.so"
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-shared","-fPIC",
                            str(Path(__file__).with_name("iford_pair55.c")),"-lm","-o",str(so)],check=True)
            f = ctypes.CDLL(str(so)).decisions55
            f.argtypes = [np.ctypeslib.ndpointer(dtype=np.float32,flags="C_CONTIGUOUS"),
                          ctypes.c_int,np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")]
            x = np.random.default_rng(55).normal(size=(16000,11)).astype(np.float32)
            x[:2,9:] = 12
            out = np.zeros(len(x),np.int32)
            self.assertEqual(f(x,len(x),out),0)
            actual = [[int(i)//2,int(out[i])] for i in np.flatnonzero(out)]
            self.assertEqual(actual[0],[0,2])
            self.assertEqual(actual,replay(split_pairs(torch.from_numpy(x)),(50,70)))

    def test_training_gradients_are_separate(self):
        from tools.codex_assets.iford_train55 import independent,torch
        z = torch.zeros(1,11,3,requires_grad=True)
        for k in (1,2):
            y = independent(z,k).softmax(1)[:,k].sum()
            grad, = torch.autograd.grad(y,z)
            self.assertTrue((grad[:,8+k]>0).all())
            self.assertFalse(grad[:,11-k].any())
        with self.assertRaises(ValueError):
            independent(z[:,:9],1)

    def test_both_frames_must_be_negative(self):
        from tools.codex_assets.iford_train55 import hard_pairs,torch
        x = torch.tensor([[2.,1.,20.,3.]],requires_grad=True)
        mask = torch.tensor([[True,True,False,True]])
        hard_pairs(x,mask).backward()
        self.assertTrue(x.grad[0,1]>0)
        self.assertFalse(x.grad[0,2:].any())
        self.assertEqual(float(hard_pairs(x,~mask)),0.)

    def test_dual_decode(self):
        from tools.codex_assets.iford_eval55 import split_pairs,torch
        x = torch.zeros(6,11)
        x[:2,9] = 5
        x[4:,10] = 5
        self.assertEqual([(i,w) for i,w,_ in split_pairs(x)],[(1,1),(5,2)])
        with self.assertRaises(ValueError):
            split_pairs(x[:,:9])
