import unittest
from voice_stress_contract import validate_voice_stress
class TestVoiceStressContract(unittest.TestCase):
    def setUp(self):
        self.a=dict(i=1,lane='A',group=2,condition=0,partition='held',source='s',voice='v0',arpa=['A'],token_ids=[2],stress=[0],hubert_paths=[[2]],reference_paths=[[3]],pcm_sha='a'*64)
        self.b=dict(self.a,i=4,historical=1,voice='v1',pcm_sha='b'*64)
    def test_valid(self):self.assertEqual(validate_voice_stress([self.a],[self.b],'v1')['fresh_pcm'],1)
    def test_reject_leakage_or_phone_change(self):
        for b in (dict(self.b,partition='dev'),dict(self.b,voice='v0'),dict(self.b,pcm_sha='a'*64),dict(self.b,arpa=['B'])):
            with self.assertRaises(ValueError):validate_voice_stress([self.a],[b],'v1')
        with self.assertRaises(ValueError):validate_voice_stress([self.a],[self.b],'v1',['b'*64])
if __name__=='__main__':unittest.main()
