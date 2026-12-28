import unittest
from source_split_contract import validate_split
class TestSourceSplitContract(unittest.TestCase):
    def setUp(self):
        self.a=dict(i=1,partition='dev',lane='A',group=2,condition=0,arpa=['K'],hubert_paths=[[2]],reference_paths=[[3]],source='old',voice='0',pcm_sha='a'*64)
        self.b=dict(self.a,i=9,historical=1,source='new',voice='2',pcm_sha='b'*64)
    def validate(self,b):return validate_split([self.a],[b],{'dev'},'new',['a'*64],{'dev':'2'})
    def test_valid(self):self.assertEqual(self.validate(self.b)['dev'],1)
    def test_fail(self):
        for q in (dict(self.b,partition='held'),dict(self.b,partition='target_diagnostic'),dict(self.b,pcm_sha='a'*64),dict(self.b,arpa=['G']),dict(self.b,voice='0')):
            with self.assertRaises(ValueError):self.validate(q)
if __name__=='__main__':unittest.main()
