import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.iford_bench import keywords, summary, ordered_scores
from tools.codex_assets.iford_events import labeled
from tools.codex_assets.iford_funasr import path_score


class BenchmarkTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"),"research torch")
    def test_backbone_history(self):
        import torch
        from tools.codex_assets.iford_factorial import backbone, HISTORY
        from tools.codex_assets.iford_word_replay import cached
        torch.set_num_threads(1)
        torch.manual_seed(1212)
        with torch.no_grad():
            for kind in ("tcn","mixed","memory"):
                net = backbone(torch,kind).eval()
                step = cached(torch,net)
                state = torch.zeros(1,64,HISTORY)
                data = torch.randn(1,32,HISTORY+6)
                outputs = []
                for block in data.split(2,2):
                    out,state = step(block,state)
                    outputs.append(out)
                torch.testing.assert_close(torch.cat(outputs,2)[:,:,HISTORY:],net(data))

    def test_dictionary(self):
        config = dict(words=["小窝小窝"], lexicon={"小": "x iǎo", "窝": "w ō"})
        vocab = {"x","iǎo","w","ō"}
        self.assertEqual(keywords(config,vocab), "x iǎo w ō x iǎo w ō @小窝小窝\n")
        with self.assertRaises(ValueError):
            keywords(config,vocab-{"ō"})
        config["words"].append("小窝小窝")
        with self.assertRaises(ValueError):
            keywords(config,vocab)

    def test_windows(self):
        spans = [(0,2,1,"a"),(2,4,0,"b"),(4,7,2,"c")]
        m = summary([(1,1),(2,2),(4,2),(6,2)],spans,["first","near","last"])
        self.assertEqual(m["hits"],[1,0])
        self.assertEqual((m["near"],m["false_events"],m["wrong_multiple"]),(1,1,1))

    def test_independent_trials(self):
        trials = [[i,i+10,0] for i in range(0,40,10)] + [[40,60,-1]]
        events = dict(kws=[[0,0],[1,0],[10,0],[31,1]],qivw=[[3,0],[20,0],[45,0]])
        m = labeled(events,trials)
        self.assertEqual(m["paired_by_slot"][0],dict(both=1,kws_only=1,qivw_only=1,neither=1))
        self.assertEqual(m["qivw"]["false_events"],1)
        self.assertEqual(m["kws"]["by_slot"][0]["duplicates"],1)

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"research numpy")
    def test_ordered_repeat(self):
        import numpy as np
        probs = np.eye(3)[[1,2,0,1,2]]
        self.assertEqual(path_score(probs,[1,2,1,2]),1.)
        self.assertEqual(path_score(probs[:3],[1,2,1,2]),0.)
        self.assertEqual(path_score(probs,[2,1,2,1]),0.)
        y = ordered_scores(np.eye(6)[[3,4,3,4]])
        self.assertEqual(y[:3,1].max(),0.)
        self.assertEqual(y[3,1],1.)
        self.assertEqual(y[:,0].max(),0.)


if __name__ == "__main__":
    unittest.main()
