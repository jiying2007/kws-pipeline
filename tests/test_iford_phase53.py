import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","numpy")), "research environment")
class Gate53(unittest.TestCase):
    def test_proposal_attribution(self):
        from tools.codex_assets.iford_eval53 import attribute
        spans = [(i,i+1,k,"") for i,k in enumerate([1,1,2,2,0])]
        a,b = attribute(spans,{"primary":{0:1,1:1,2:2}},[(0,1),(2,2),(2,1),(3,1)])
        self.assertEqual((a["correct"],a["filtered"],a["primary"]),(1,1,2))
        self.assertEqual((b["extra_event"],b["no_correct_proposal"],b["trials"]),(1,1,2))

    def test_offset_cancellation_and_swapped_hit(self):
        from tools.codex_assets.iford_eval53 import regressions
        base = [2,2,1,0,1,0,0,0]
        rows = {name:{"base":base, "candidate":base.copy()} for name in ("a","b","c")}
        rows["a"]["candidate"][2] -= 1
        rows["b"]["candidate"][2] += 1
        rows["c"]["candidate"][6:] = [1,1]
        self.assertEqual(regressions(rows,"candidate"),["b","c"])

    def test_shifted_endpoints(self):
        from tools.codex_assets.iford_capture53 import label,torch
        from tools.codex_assets.iford_train53 import peak_pair
        x = torch.zeros(8,6,136)
        y = label(2,45,0,8)
        z = label(2,45,4480,8)
        pairs = peak_pair([(x,y,0),(x,z,4480)],2,13)
        for start,(lo,hi),target in zip((13,21),pairs,(y,z)):
            self.assertEqual([lo-start,hi-start], [int(torch.where(target==2)[0][i]) for i in (0,-1)])
        self.assertNotEqual(pairs[0][0]-13,pairs[1][0]-21)

    def test_invalid_and_negative_views(self):
        from tools.codex_assets.iford_capture53 import label,torch
        from tools.codex_assets.iford_train53 import peak_pair
        self.assertFalse(label(0,100,100,10).any())
        with self.assertRaises(ValueError):
            label(1,100,0,1)
        x = torch.zeros(8,6,136)
        y = label(1,40,0,8)
        with self.assertRaises(ValueError):
            peak_pair([(x,y,0),(x,y,0)],1,0)
        with self.assertRaises(ValueError):
            peak_pair([(x,y,0),(x,y,640)],2,0)
