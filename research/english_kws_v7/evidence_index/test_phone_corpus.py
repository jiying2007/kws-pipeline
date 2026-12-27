import unittest
from phone_corpus import reserved,select,split_key,bare,edit
class TestPhoneCorpus(unittest.TestCase):
    def test_target_exclusion(self):
        b={('M','EH','R','OW')};full={('HH','EY','M','EH','R','OW')}
        self.assertTrue(reserved(['M','EH1','M','OW0'],b,full));self.assertTrue(reserved(['N','HH','EY1','M','EH1','R','OW0','T'],b,full));self.assertFalse(reserved(['K','AE1','T'],b,full))
    def test_balanced_deterministic(self):
        q=[dict(word=str(i),stem=str(i),phones=p,freq=3.)for i,p in enumerate([['K','AE1','T'],['K','AE1','S'],['ZH','UW1','P'],['M','IH1','N']])]
        a=select(q,2);self.assertEqual(a,select(q,2));self.assertTrue(len({x['word']for x in a})==2);self.assertEqual(split_key(q[0]),split_key(q[0]))
if __name__=='__main__':unittest.main()
