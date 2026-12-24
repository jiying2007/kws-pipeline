import unittest
from source_ordinal import leave_one_source_targets
class TestSourceOrdinal(unittest.TestCase):
    def test_self_exclusion(self):
        a=leave_one_source_targets({"a":100,"b":2,"c":-2})
        b=leave_one_source_targets({"a":-100,"b":2,"c":-2})
        self.assertEqual(a["a"],.5)
        self.assertEqual(a["a"],b["a"])
        self.assertGreater(a["b"],b["b"])
    def test_missing(self):
        a=leave_one_source_targets({"a":None,"b":4,"c":6})
        self.assertIsNone(a["b"]);self.assertIsNone(a["c"])
        self.assertGreater(a["a"],.5)
    def test_symmetry(self):
        x={"a":2,"b":5,"c":-3}
        a=leave_one_source_targets(x);b=leave_one_source_targets({k:-v for k,v in x.items()})
        for k in x:self.assertAlmostEqual(a[k]+b[k],1.)
    def test_invalid(self):
        for x in ({"a":1,"b":2},{"a":float("nan"),"b":2,"c":3},{"":0,"b":2,"c":3}):
            with self.assertRaises(ValueError):leave_one_source_targets(x)
        with self.assertRaises(ValueError):leave_one_source_targets({"a":1,"b":2,"c":3},scale=0)
if __name__=="__main__":unittest.main()
