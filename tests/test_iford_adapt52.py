import importlib.util
import unittest

@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","numpy")), "research environment")
class Gate52(unittest.TestCase):
    def test_augmentation_preserves_time_and_range(self):
        import numpy as np
        from tools.codex_assets.iford_capture52 import augment
        wave = np.linspace(-20000,20000,16000)
        for mode in range(4):
            a = augment(wave,wave[::-1],mode,np.random.default_rng(7))
            b = augment(wave,wave[::-1],mode,np.random.default_rng(7))
            np.testing.assert_array_equal(a,b)
            self.assertEqual(a.shape,wave.shape)
            self.assertEqual(a.dtype,np.dtype("<i2"))
            if mode==2:
                self.assertEqual((int(a.min()),int(a.max())),(-32768,32767))
            if mode==3:
                self.assertLess(abs(a).max(),5000)
        with self.assertRaises(ValueError):
            augment(wave,wave,4,np.random.default_rng(2))

    def test_shard_rejects_mixed_encoder(self):
        import tempfile
        from pathlib import Path
        from tools.codex_assets.iford_adapt52 import training,torch
        with tempfile.TemporaryDirectory() as d:
            torch.save(dict(image="different",rows=[]),Path(d)/"part0.pt")
            with self.assertRaisesRegex(ValueError,"encoder"):
                training(Path(d))
