import unittest
from native_lexicon_bridge import align_phones,train_bridge,bridge_decode,context_keys,bridge_segments
class BridgeTests(unittest.TestCase):
    def test_deletion_and_context(self):
        p={'A':[(1,)],'T':[(2,)],'N':[(3,)]}
        train=[(('A0','T','N'),(1,3))]*5+[(('T','A1'),(2,1))]*5
        self.assertEqual(align_phones(*train[0],p),((1,),(),(3,)))
        c=train_bridge(train,p)
        self.assertEqual(bridge_decode(('A0','T','N'),p,c),(1,3))
        self.assertEqual(bridge_decode(('T','A1'),p,c),(2,1))
    def test_unknown_and_unreachable(self):
        with self.assertRaises(ValueError):align_phones(('X',),(1,),{'A':[(1,)]})
        with self.assertRaises(ValueError):align_phones(('A',),(1,2,3,4),{'A':[(1,)]})
    def test_directional_contexts_are_distinct(self):
        l=context_keys(("A0","T"),1)
        r=context_keys(("T","A0"),0)
        self.assertNotEqual(l[1],r[2])
    def test_protected_phone_cannot_delete_or_flip(self):
        p={"R":[(1,)],"M":[(2,)],"A":[(3,)]}
        c={("base","R"):{(2,):9}}
        self.assertEqual(bridge_segments(("R","A0"),p,c),((2,),(3,)))
        self.assertEqual(bridge_segments(("R","A0"),p,c,protected={"R","M"}),((1,),(3,)))
        with self.assertRaises(ValueError):bridge_segments(("R",),{"R":[(1,),(2,)]},{},protected={"R"})
    def test_unseen_backoff(self):
        p={'A':[(1,)],'T':[(2,)]}
        self.assertEqual(bridge_decode(('A1','T'),p,{}),(1,2))
if __name__=='__main__':unittest.main()
