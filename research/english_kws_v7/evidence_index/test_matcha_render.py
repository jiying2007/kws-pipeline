import unittest
import numpy as np
from matcha_render import token_sequence,inverse_vocos
from source_pair_identity import paired_identity
class MatchaRenderTests(unittest.TestCase):
    def test_exact_tokens(self):
        v={'_':0,'^':1,'$':2,'a':3,' ':4,'b':5}
        np.testing.assert_array_equal(token_sequence(['a',' ','b'],v),[0,1,0,3,0,4,0,5,0,2,0])
    def test_inverse(self):
        N,H,T=32,8,6;w=np.hanning(N+1)[:-1];x=np.random.default_rng(2).normal(size=(T-1)*H+N)
        c=np.stack([np.fft.rfft(x[i*H:i*H+N]*w)for i in range(T)],1)
        np.testing.assert_allclose(inverse_vocos(np.abs(c),np.cos(np.angle(c)),np.sin(np.angle(c)),N,H),x[N//2:-N//2],atol=1e-12)
    def test_invalid(self):
        with self.assertRaises(ValueError):inverse_vocos(np.ones((3,2)),np.ones((3,2)),np.ones((3,2)),32,8)
    def test_pair_root_and_speaker(self):
        a=dict(partition='dev',path=[1],pcm_sha='a'*64,model_sha='b'*64,root='A',dataset='HIFI',speaker_id='92')
        b=dict(a,pcm_sha='c'*64,model_sha='d'*64,root='B')
        self.assertEqual(paired_identity(a,b)['speaker_status'],'MATCHED_DATASET_ID')
        self.assertEqual(paired_identity(a,dict(b,dataset='LJ'))['speaker_status'],'CROSS_DATASET_IDENTITY_UNVERIFIED')
        for bad in (dict(b,partition='held'),dict(b,pcm_sha=a['pcm_sha']),dict(b,root='A'),dict(b,model_sha=a['model_sha'])):
            with self.assertRaises(ValueError):paired_identity(a,bad)
if __name__=='__main__':unittest.main()
