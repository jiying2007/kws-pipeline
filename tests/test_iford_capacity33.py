import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class DiagnosticTest(unittest.TestCase):
    def test_repeat_misses(self):
        from tools.codex_assets.iford_repeat_misses import reason
        peak,low = [.1,.2,.7],[.7,.2,.1]
        self.assertEqual(reason([low,peak],0,2,.5,[]),"isolated")
        self.assertEqual(reason([peak,peak],1,2,.5,[]),"cooldown")
        self.assertEqual(reason([low],0,1,.5,[]),"low")
        self.assertEqual(reason([[.1,.5,.4]],0,1,.4,[]),"outscored")
        for events,key in (([2],"hit"),([1],"wrong"),([2,2],"multiple")):
            self.assertEqual(reason([peak,peak],0,2,.5,events),key)

    def test_maxima_do_not_change_threshold(self):
        from tools.codex_assets.iford_teacher_check import SUITES, repeat_diagnostic, select
        curves = {s:{str(i):dict(false_events=23,hits=[0,9]) for i in range(30,100)}
                  for s in SUITES}
        self.assertIsNone(repeat_diagnostic(curves)["budget"])
        for suite in SUITES:
            for t in (40,55):
                curves[suite][str(t)] = dict(false_events=0,hits=[0,t//10])
        self.assertEqual(repeat_diagnostic(curves),dict(unrestricted=9,budget=5))
        self.assertEqual(select(curves),40)


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs research torch")
class CapacityTest(unittest.TestCase):
    def test_shift_does_not_wrap_or_cross_sources(self):
        import torch
        from tools.codex_assets.iford_factorial import shift_extra
        for delay in (-2,0,2,8,-8):
            original = torch.arange(10.).view(10,1).repeat(1,6)
            actual = original.clone()
            shift_extra(torch,actual[2:8],delay)
            for i in range(len(original)):
                if not 2<=i<8:
                    self.assertTrue(torch.equal(actual[i],original[i]))
                elif 2<=i-delay<8:
                    self.assertTrue(torch.equal(actual[i],original[i-delay]))
                else:
                    self.assertEqual(actual[i].tolist(),[-1.]*4+[0.]*2)

    def test_cached_backbones(self):
        import torch
        from tools.codex_assets.iford_factorial import backbone,HISTORY
        from tools.codex_assets.iford_word_replay import cached
        torch.set_num_threads(1)
        torch.manual_seed(1212)
        with torch.no_grad():
            for width,head in ((64,True),(128,False),(192,False),(288,False)):
                model = backbone(torch,"mixed",width,head).eval()
                step = cached(torch, model)
                frames = torch.randn(1,32,HISTORY+4)
                state = torch.zeros(1,width,HISTORY)
                out = []
                for chunk in frames.split(2,2):
                    y,state = step(chunk,state)
                    out.append(y)
                torch.testing.assert_close(torch.cat(out,2)[:,:,HISTORY:],model(frames),
                                           rtol=.0002,atol=.0002)
                self.assertEqual(state.numel(),width*HISTORY)

    def test_repeat_head_is_independent(self):
        import torch
        from tools.codex_assets.iford_factorial import backbone
        m = backbone(torch,"mixed",64,True)
        x = torch.randn(2,64,7)
        y = m.words(x)
        with torch.no_grad():
            m.words.repeat[-1].bias.add_(1)
        z = m.words(x)
        torch.testing.assert_close(y[:,:2],z[:,:2])
        torch.testing.assert_close(y[:,2]+1,z[:,2])


if __name__=="__main__":
    unittest.main()
