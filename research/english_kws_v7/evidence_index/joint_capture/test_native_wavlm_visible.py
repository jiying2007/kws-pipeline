"""Optional exact-checkpoint integration. No network, no download in CI."""
import os,unittest
from pathlib import Path
import numpy as np
from causal_blocks import windows
class ClockTests(unittest.TestCase):
    def test_physically_available(self):
        a=np.arange(16000,dtype=np.int16);w,c,t=windows(a);b=a.copy();b[t[11]:]*=-1;u,_,_=windows(b)
        self.assertTrue(np.array_equal(w[:3],u[:3]));self.assertEqual(w.shape[1],5200)
        self.assertEqual(t[3],1360);self.assertLessEqual(t[-1],len(a));self.assertEqual(t[7]-t[3],1280)
    @unittest.skipUnless(os.getenv('KWS_WAVLM_LOCAL_CONFIG')and os.getenv('KWS_WAVLM_LOCAL_WEIGHT')and os.getenv('KWS_WAVLM_SHA256'),'explicit licensed local checkpoint only')
    def test_exact_model_suffix(self):
        import torch
        from native_wavlm_visible import load_encoder,encode_windows
        torch.set_num_threads(2)
        m=load_encoder(os.environ['KWS_WAVLM_LOCAL_CONFIG'],os.environ['KWS_WAVLM_LOCAL_WEIGHT'],os.environ['KWS_WAVLM_SHA256'])
        a=np.random.default_rng(5).integers(-2048,2048,16000,dtype=np.int16);w,c,t=windows(a);b=a.copy();b[t[11]:]*=-1;u,_,_=windows(b)
        x=encode_windows(m,w[:3]);y=encode_windows(m,u[:3]);self.assertTrue(all(np.array_equal(x[i],y[i])for i in x))
if __name__=='__main__':unittest.main()
