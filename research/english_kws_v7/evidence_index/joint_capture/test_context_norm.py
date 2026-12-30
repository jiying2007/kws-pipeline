import unittest,os
import numpy as np
from context_norm import paired_windows,encode_native_and_norm_tail,diagnose_first_conv
class T(unittest.TestCase):
    def test_physical(self):
        a=np.arange(40000,dtype=np.int16);s,l,c,t=paired_windows(a)
        self.assertEqual((s.shape[1],l.shape[1]),(5200,15440));self.assertTrue(np.array_equal(s,l[:,-5200:]));self.assertEqual(t[3],1360)
        self.assertEqual(t[7]-t[3],1280);self.assertLessEqual(t[-1],len(a))
    def test_suffix(self):
        a=np.random.default_rng(1).integers(-2000,2000,40000,dtype=np.int16);s,l,c,t=paired_windows(a);b=a.copy();b[t[15]:]*=-1;ss,ll,_,_=paired_windows(b);self.assertTrue(np.array_equal(s[:4],ss[:4]));self.assertTrue(np.array_equal(l[:4],ll[:4]))
    def test_short(self):
        s,l,c,t=paired_windows(np.zeros(1300,np.int16));self.assertEqual(len(s),0);self.assertEqual(len(l),0)
    @unittest.skipUnless(os.getenv('KWS_WAVLM_LOCAL_CONFIG')and os.getenv('KWS_WAVLM_LOCAL_WEIGHT')and os.getenv('KWS_WAVLM_SHA256'),'explicit local model required')
    def test_actual(self):
        import torch
        from native_wavlm_visible import load_encoder
        torch.set_num_threads(2)
        m=load_encoder(os.environ['KWS_WAVLM_LOCAL_CONFIG'],os.environ['KWS_WAVLM_LOCAL_WEIGHT'],os.environ['KWS_WAVLM_SHA256'])
        a=np.random.default_rng(3).integers(-12000,12000,40000,dtype=np.int16);s,l,c,t=paired_windows(a)
        q=diagnose_first_conv(m,l[:2],s[:2]);self.assertEqual(q['noop_max'],0);self.assertEqual(q['capture_max'],0);self.assertLess(q['pre_groupnorm_max'],1e-5)
        b=a.copy();b[t[15]:]*=-1;ss,ll,_,_=paired_windows(b);x=encode_native_and_norm_tail(m,l[:4],s[:4]);y=encode_native_and_norm_tail(m,ll[:4],ss[:4])
        self.assertTrue(all(np.array_equal(x[k],y[k])for k in x));self.assertTrue(all(v.shape==(16,768)for v in x.values()))
if __name__=='__main__':unittest.main()
