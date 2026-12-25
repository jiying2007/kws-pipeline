import unittest
from native_phone_paths import native_phone_paths

class NativePhonePathTests(unittest.TestCase):
    def test_deduplicated_whole_reference_paths(self):
        m={'A':[['X'],['Y','Z']],'B':[['Z']],'C':[['Y','Z','Z']]}
        u={'X':1,'Y':2,'Z':3}
        self.assertEqual(native_phone_paths([['A','B'],['C']],m,u),[(1,3),(2,3,3)])
    def test_cap_before_enumeration(self):
        with self.assertRaises(ValueError):
            native_phone_paths([['A']*20],{'A':[['X'],['Y']]},{'X':1,'Y':2},cap=4096)
    def test_missing_blank_duplicate(self):
        for m,u in [({},{}),({'A':[[]]},{}),({'A':[['X']]},{'X':0}),({'A':[['X']]},{}),({'A':[['X'],['X']]},{'X':1})]:
            with self.subTest(m=m,u=u),self.assertRaises(ValueError):
                native_phone_paths([['A']],m,u)
if __name__=='__main__':unittest.main()
