import unittest
from paired_pronunciation_metrics import paired_contract_metrics

def row(k,e,m,**kw):
    return dict(sha=k,word='ordinary',cohort='held',refs=7,alternatives=2,
                errors=e,min_errors=m,strict=m==0,canonical_strict=e==0,**kw)

class PairedContractTests(unittest.TestCase):
    def test_paired_reversal_and_alternate_only(self):
        a=[row('a',2,2),row('b',1,1),row('c',0,0)]
        b=[row('c',0,0),row('a',3,1),row('b',1,0)]
        q=paired_contract_metrics(a,b)
        self.assertEqual(q['rows'],3)
        self.assertEqual(q['refs'],21)
        self.assertEqual((q['a_canonical'],q['b_canonical'],q['a_min'],q['b_min']),(3,4,3,1))
        self.assertEqual(q['opposite_rank_rows'],1)
        self.assertEqual(q['status_transitions'],{'neither->neither':1,'neither->alternate_only':1,'canonical->canonical':1})
    def test_disappearing_duplicate_or_changed_contract(self):
        a=[row('a',2,2),row('b',1,1)]
        for b in [a[:1],a+[a[0]], [dict(a[0],refs=6),a[1]], [dict(a[0],word='other'),a[1]],
                  [dict(a[0],alternatives=3),a[1]], [dict(a[0],cohort='train'),a[1]]]:
            with self.subTest(b=b),self.assertRaises(ValueError):
                paired_contract_metrics(a,b)
    def test_impossible_exact_or_negative_error(self):
        for b in [dict(row('a',1,1),strict=True),dict(row('a',1,0),canonical_strict=True),
                  row('a',-1,-1),row('a',1,2),dict(row('a',1,0),alternatives=1)]:
            with self.subTest(b=b),self.assertRaises(ValueError):
                paired_contract_metrics([row('a',1,1)],[b])

if __name__=='__main__':unittest.main()
