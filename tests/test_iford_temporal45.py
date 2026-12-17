import ctypes
import importlib.util
import json
import os
from pathlib import Path
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("numpy","torch")), "research environment")
class TemporalTests(unittest.TestCase):
    def test_history(self):
        import torch
        from tools.codex_assets.iford_temporal45 import history
        x = torch.arange(20).reshape(10,2)
        h = history(x)
        self.assertTrue(torch.equal(h[:,-1],x))
        self.assertFalse(h[0,:-1].any())
        self.assertTrue(torch.equal(h[7],x[2:8]))

    def test_split_bands(self):
        import numpy as np
        from tools.codex_assets.iford_temporal45 import features
        q = np.zeros((1,10,5))
        h = np.zeros((1,512))
        q[0,4,1],q[0,5,1]=.25,1.
        self.assertEqual(list(features(q,h)[0,128::4]),[.5,1.])
        q[0,1,0]=float("nan")
        with self.assertRaises(ValueError):
            features(q,h)

    def test_prefix_alignment(self):
        import numpy as np
        from tools.codex_assets.iford_temporal45 import views
        voice = np.ones(8000)*1000
        rows = list(views(voice,2,7000,[1,5,9,15],np.random.default_rng(1),voice))
        for _,delay,rate,end in rows:
            self.assertAlmostEqual((end-delay)*rate,7000)
        self.assertGreater(rows[1][1],len(voice))

    @unittest.skipUnless(os.environ.get("IFORD_PARITY45"),"needs compiled head")
    def test_export(self):
        self.compare_export(None)

    @unittest.skipUnless(os.environ.get("IFORD_PARITY46") and os.environ.get("IFORD_PARITY45"),
                         "needs both research builds")
    def test_export46(self):
        self.compare_export(Path(os.environ["IFORD_PARITY46"]))

    def compare_export(self, candidate):
        import numpy as np
        from tools.codex_assets.iford_replay45 import temporal, proposals
        root = Path(os.environ["IFORD_PARITY45"])
        dll = ctypes.CDLL(str((candidate or root)/"parity.so"))
        dll.check45()
        dll.replay45.argtypes = [ctypes.c_void_p]*5+[ctypes.c_int]
        dll.replay45.restype = None
        models = [json.loads((root/n).read_text()) for n in ("control.json","continuous/seed2.json")]
        for name in ("mixed","repeat","transfer","clean","overlap","speech","background"):
            d = np.load(root/(name+".npz"))
            q,h,p,s = [np.ascontiguousarray(d[k],dtype=np.float32) for k in ("q","h","peaks","seq")]
            out = np.empty((len(q),8 if candidate else 6),np.float32)
            dll.replay45(*(x.ctypes.data for x in (q,h,p,s,out)),len(q))
            a,b = [temporal.predict(m,q,h) for m in models]
            np.testing.assert_allclose(out[:,:4],np.column_stack((a,b)),atol=2e-5)
            t = np.arange(len(q))
            events = {}
            if candidate:
                c = temporal.predict(json.loads((candidate/"large-45.json").read_text()),q,h)
                np.testing.assert_allclose(out[:,6:],c,atol=2e-5)
                events.update(proposals(t,c,.999))
            events.update(proposals(t,np.sqrt(p*a),.7))
            events.update(proposals(t,b,.999))
            events.update(proposals(t,s,.7))
            self.assertEqual(events,{i:int(v) for i,v in enumerate(out[:,4]) if v})
