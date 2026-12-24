import unittest
from context_budget import contexts,select_budget,paired_word_delta
class T(unittest.TestCase):
    def test_novel(self):
        x=[dict(id='a',family='a',lab=['A','B','C']),dict(id='b',family='b',lab=['X','Y','Z'])]
        a,g=select_budget(x,[['A','B','C']],{3:1},'x','coverage')
        self.assertEqual(a,['b']); self.assertEqual(g,{'2':4,'3':3})
        self.assertEqual(select_budget(x[::-1],[['A','B','C']],{3:1},'x','coverage'),(a,g))
    def test_family(self):
        x=[dict(id='a',family='a',lab=['A','B','C']),dict(id='b',family='a',lab=['X','Y','Z'])]
        with self.assertRaises(ValueError):select_budget(x,[],{3:2},'x','hash')
    def test_invalid(self):
        with self.assertRaises(ValueError):contexts(['^'])
        with self.assertRaises(ValueError):select_budget([dict(id='a',family='a',lab=['A'])]*2,[],{1:1},'x','hash')
    def test_paired_delta(self):
        rows=[dict(word='a',voice='F',source=s,sha=s,errors=1,refs=3,strict=False) for s in ('pink','vtl')]
        after=[dict(q,errors=0,strict=True) for q in rows]
        self.assertEqual(paired_word_delta(rows,after),dict(words=1,wins=1,losses=0,ties=0,error_delta=-2))
        with self.assertRaises(ValueError):paired_word_delta(rows,after[:1])
        with self.assertRaises(ValueError):paired_word_delta(rows,[dict(after[0],sha='bad'),after[1]])
if __name__=='__main__':unittest.main()
