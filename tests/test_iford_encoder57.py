import importlib.util
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","numpy")), "research stack")
class Encoder57(unittest.TestCase):
    def test_correct_then_wrong_is_a_regression(self):
        from tools.codex_assets.iford_gate57 import compare_trials
        result = compare_trials(dict(events=[[1,1]]),dict(events=[[1,1],[3,2]]),
                                [(0,5,1,"")],["playback"])
        self.assertEqual(result["lost"],[0])
        self.assertEqual(result["new_wrong"],[0])
        self.assertEqual(result["extra_false"],[])

    def test_window_edges_do_not_form_false_pairs(self):
        from tools.codex_assets.iford_train57 import torch,event_margin
        y = torch.tensor([[1,0,1,1],[1,1,0,0]])
        x = torch.tensor([[8.,-1.,1.,2.],[2.,3.,0.,-2.]],requires_grad=True)
        loss = event_margin(x,y,y==0,1)
        loss.backward()
        self.assertEqual(float(x.grad[0,0]),0.)
        self.assertLess(float(x.grad[0,2]),0.)
        self.assertGreater(float(x.grad[1,3]),0.)
        self.assertEqual(float(event_margin(x,y,y==0,2)),0.)

    def test_reject_shifted_warmup(self):
        from tools.codex_assets.iford_capture57 import np,bounds,merge
        x = np.arange(2*503*9,dtype=np.float32).reshape(-1,9)
        parts = []
        for i in range(4):
            lo,start,end = bounds(503,i)
            part = x[2*lo:2*end].copy()
            if i:
                part[:126] = -1
            parts.append(part)
        np.testing.assert_array_equal(merge(parts,503),x)
        parts[1][130,1] = -2
        with self.assertRaises(AssertionError):
            merge(parts,503)

    def test_cached_mixed_encoder_forgets_pre_roll(self):
        from tools.codex_assets.iford_capture57 import bounds,merge,np,torch
        from tools.codex_assets.iford_train57 import cached,data
        with torch.no_grad(),torch.random.fork_rng(devices=[]):
            torch.manual_seed(57)
            model = cached(torch,data.backbone(torch,"mixed",64).eval())
            x = torch.randn(1,32,640)
            def run(lo,hi):
                history = torch.zeros(1,64,data.HISTORY)
                frames = []
                for pair in x[:,:,2*lo:2*hi].split(2,dim=2):
                    y,history = model(pair,history)
                    frames.append(y[0].T.numpy())
                return np.concatenate(frames)
            parts = []
            for i in range(4):
                lo,_,end = bounds(320,i)
                parts.append(run(lo,end))
            np.testing.assert_array_equal(run(0,320),merge(parts,320))

    def test_summary_rejects_changed_events(self):
        from tools.codex_assets.iford_report57 import summarize,events_report
        info = dict(spans=[(0,3,1,"")],names=["greeting"])
        base = events_report([[2,1]],**info)
        fake = dict(base,events=[])
        with self.assertRaisesRegex(ValueError,"bad counts"):
            summarize({"held":{"ref":base,"candidate":fake}},{"held":info},"ref")

    def test_padding_and_uncertain_positions_have_no_gradient(self):
        from tools.codex_assets.iford_train57 import alignment_loss,torch
        pred = torch.randn(2,5,324,requires_grad=True)
        target = torch.zeros(2,5,330)
        target[:,1:3,10] = 1
        target[:,1,6:10] = -1
        target[:,2,6] = 1
        alignment_loss(pred,target).backward()
        self.assertFalse(pred.grad[:,[0,3,4]].count_nonzero())
        self.assertFalse(pred.grad[:,1,:4].count_nonzero())
        self.assertTrue(pred.grad[:,1,4:].count_nonzero())
        self.assertTrue(pred.grad[:,2,:4].count_nonzero())

    def test_external_supervision_rejects_wrong_channel_count(self):
        from tools.codex_assets.iford_train57 import torch,data
        items = [(None,1,1,torch.zeros(2,6),"x")]
        with self.assertRaisesRegex(ValueError,"330"):
            data.fit(torch,items,2,1,"D",stream_trainer=lambda:None,stream_aux=True)

    def test_reserve_cannot_be_used_by_training_sampler(self):
        from tools.codex_assets.iford_reserve57 import r
        with self.assertRaisesRegex(ValueError,"disjoint"):
            next(r.old.bench.r.c.speech_probes(training=True,reserve57=True))
