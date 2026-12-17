import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","numpy","onnx")),
                     "research dependencies")
class Gate51(unittest.TestCase):
    def test_pcm_phase(self):
        from tools.codex_assets.iford_phase51 import shift
        raw = bytes(range(10))
        self.assertEqual(shift(raw,0),raw)
        self.assertEqual(shift(raw,2),bytes(4)+raw[:-4])
        self.assertEqual(shift(raw,-2),raw[4:]+bytes(4))
        with self.assertRaises(ValueError):
            shift(raw,5)

    def test_signed_quantization(self):
        from tools.codex_assets.iford_fsmn51 import fake,torch
        x = torch.tensor([-300.,-.6,.6,300.],requires_grad=True)
        y = fake(x,2.)
        self.assertEqual(y.tolist(),[-254.,0.,0.,254.])
        y.sum().backward()
        self.assertEqual(x.grad.tolist(),[1.]*4)

    def test_feedback_isolation(self):
        import numpy as np
        from tools.codex_assets.iford_state51 import measure
        def run(x,states):
            out = np.zeros((1,1,10,2601),np.float32)
            out[0,0,:,0] = states[2].mean()*12
            return [out,*states]
        def sim(x,states):
            result = run(x,states)
            result[3] = np.ones_like(states[2])
            return result
        sample = np.zeros((29,400),np.float32)
        report = measure([sample,sample],run,sim)
        self.assertEqual(report["chunks"],4)
        self.assertEqual(report["delta"]["live"]["over01"],20)
        self.assertEqual(report["delta"]["fix2"]["over01"],0)
        self.assertEqual(report["delta"]["fix3"]["over01"],20)
        self.assertEqual(report["delta"]["float_states"]["over01"],0)
