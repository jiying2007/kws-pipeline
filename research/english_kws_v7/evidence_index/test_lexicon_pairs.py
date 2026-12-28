import unittest
from lexicon_pairs import *
class LexiconPairsTests(unittest.TestCase):
    def test_real_pair_and_omission(self):
        rows=candidate_families(['rate R EY1 T','mate M EY1 T','vane V EY1 N','bane B EY1 N'],{'rate':4,'mate':4,'vane':4,'bane':4},set('R M V B EY T N'.split()),set())
        a=next(x for x in rows if x['lane']=='A');self.assertEqual(a['roles'],[['R','EY1','T'],['M','EY1','T'],['EY1','T']])
        self.assertEqual(len(rows),2)
    def test_intervocalic(self):
        rows=candidate_families(['tiring T AY1 R IH0 NG','timing T AY1 M IH0 NG'],{'tiring':4,'timing':4},set('T AY R M IH NG'.split()),set())
        self.assertEqual(rows[0]['stratum'],'intervocalic');self.assertEqual(rows[0]['roles'][2],['T','AY1','IH0','NG'])
    def test_group_before_split(self):
        rows=[dict(lane='A',stratum='onset',tail=['EY1','T'],words=['rate','mate'],score=4,roles=[['R','EY1','T'],['M','EY1','T'],['EY1','T']]),dict(lane='A',stratum='onset',tail=['EY1','T','S'],words=['rates','mates'],score=3,roles=[['R','EY1','T','S'],['M','EY1','T','S'],['EY1','T','S']])]
        self.assertEqual(len(choose_families(rows)),1)
    def test_excluded_history(self):
        self.assertEqual(candidate_families(['rate R EY1 T','mate M EY1 T'],{'rate':4,'mate':4},{'R','M','EY','T'},{('EY','T')}),[])
if __name__=='__main__':unittest.main()
