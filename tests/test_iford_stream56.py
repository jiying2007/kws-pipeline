import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch","numpy")), "research environment")
class Gate56(unittest.TestCase):
    def test_full_stream_negative_label(self):
        from tools.codex_assets.iford_chain56 import np,trial_activity,events_report
        from tools.codex_assets.iford_report56 import compare
        spans = [(0,4,-1,"mixed")]
        trial_activity(np.zeros((4,6),np.int32),spans)
        old = events_report([],spans,["mixed"])
        new = events_report([[3,2]],spans,["mixed"])
        self.assertEqual(new["bad"],[0])
        self.assertEqual(new["metrics"][2],1)
        self.assertEqual(compare(old,new,spans)["extra_false"],[[0,2,1]])

    def test_scan_calibration_keeps_training_negative_below_boundary(self):
        from tools.codex_assets.iford_calibrate56 import fit,np
        x = np.array([[0,.8,.01,.8],[0,.9,.05,.75],[0,.7,.2,.4],[.8,0,.8,.2]])
        coef,stats = fit(x,np.array([2,2,0,1]))
        self.assertEqual(stats["hard_negative"],1)
        self.assertGreater(stats["accepted"],0)
        self.assertLess(x[2]@coef[:4]+coef[4],0)
        with self.assertRaises(ValueError):
            fit(x,np.zeros(4))

    def test_independent_scan_and_causal_suppression(self):
        from tools.codex_assets.iford_independent56 import combine,scan_word,np
        self.assertEqual(scan_word([0,0],[.75,.74]),1)
        self.assertEqual(scan_word([0,.50],[0,.89]),0)
        self.assertEqual(scan_word([0,.50],[0,.89],require_support=False),2)
        coef = np.array([0,1,0,1,-1],np.float32)
        self.assertEqual(scan_word([0,.50],[0,.51],coef=coef),2)
        self.assertEqual(scan_word([0,.50],[0,.49],coef=coef),0)
        self.assertEqual(scan_word([0,.49],[0,.99],coef=coef),0)
        self.assertEqual(scan_word([0,.50],[0,float(np.float32(.90))]),2)
        self.assertEqual(scan_word([.55,0],[.99,0]),0)
        self.assertEqual(combine([[12,1],[18,1],[45,2]],{7:1,12:2,15:2,23:1,37:1}),
                         [[7,1],[15,2],[37,1],[45,2]])
        self.assertEqual(combine([[7,2],[12,2]],{7:1}),[[7,2],[12,2]])

    def test_trial_timing_and_failed_request_attribution(self):
        from tools.codex_assets.iford_chain56 import np,trial_activity
        from tools.codex_assets.iford_report56 import diagnose
        spans = [(0,3,1,""),(3,5,1,""),(5,7,2,""),(7,9,2,"")]
        out = np.zeros((9,6),np.int32)
        out[1,1],out[3,1],out[5,1] = 1,1,3
        out[[3,5],2] = 1
        old = dict(good=[0],events=[[2,1]])
        new = dict(good=[0],events=[[1,1]],activity=trial_activity(out,spans),
                   requests=3,checks=2,extra=0)
        result = diagnose(old,new,spans)
        self.assertEqual(result[1]["paired_shift_ms"],[-40])
        self.assertEqual(result[1]["counts"]["failed_with_target_request"],1)
        self.assertEqual(result[2]["counts"]["failed_other_or_scan_only"],1)
        self.assertEqual(result[2]["counts"]["failed_without_request"],1)
        with self.assertRaises(ValueError):
            trial_activity(out,spans[:-1])
        with self.assertRaises(ValueError):
            diagnose(old,dict(new,checks=1),spans)

    def test_compare_does_not_mask_swapped_trials_or_words(self):
        from tools.codex_assets.iford_report56 import compare
        spans = [(0,2,1,""),(2,4,1,""),(4,6,0,"")]
        old = dict(events=[[1,1],[4,1]],good=[0],metrics=[1,0,1,0,0,0])
        new = dict(events=[[2,1],[5,2]],good=[1],metrics=old["metrics"])
        diff = compare(old,new,spans)
        self.assertEqual(diff["gained"],[1])
        self.assertEqual(diff["lost"],[0])
        self.assertEqual(diff["extra_false"],[[2,2,1]])

    def test_capture_keeps_state_but_resets_between_streams(self):
        from tools.codex_assets.iford_s02_56 import np,infer
        class Net:
            def set_input(self,k,x):
                if k==1:
                    self.state = x
            def invoke(self):
                self.state += 1
            def get_output(self,k):
                if k:
                    return self.state
                return np.full((1,1,2,11),self.state.flat[0],np.float32)
        net = Net()
        x = np.zeros((6,32),np.float32)
        for _ in range(2):
            np.testing.assert_array_equal(infer(net,x,11)[:,0],[1,1,2,2,3,3])
        with self.assertRaises(ValueError):
            infer(net,x,9)
        with self.assertRaises(ValueError):
            infer(net,x[:-1],11)

    def test_primary_alignment_and_no_future_features(self):
        from tools.codex_assets.iford_heads41 import primary_features,torch,np
        x = torch.randn(120,9,generator=torch.Generator().manual_seed(56))
        a = primary_features(x)[2]
        b = primary_features(x[:80])[2]
        self.assertEqual(a.shape,(119,32))
        np.testing.assert_allclose(a[:79],b,rtol=1.e-5,atol=1.e-6)
        with self.assertRaises(ValueError):
            primary_features(x[:,:8])

    def test_weak_repeat_requires_verifier(self):
        from tools.codex_assets.iford_chain56 import run_chain,np
        root = Path(__file__).resolve().parents[1]
        libraries = ["iford-gate49/b","iford-gate46","iford-gate45","iford-gate43","iford-heads41"]
        includes = [root/"build"/v for v in libraries]
        if not all(v.is_dir() for v in includes):
            self.skipTest("needs generated research weights")
        levels = np.zeros(7,np.int32)
        z = np.zeros((14,11),np.float32)
        z[:,0] = 10
        z[:2,10] = 10.3
        z[:,3] = 10
        inputs = [z,levels,np.array([6],np.int32),np.zeros((1,10,5),np.float32),np.zeros((1,512),np.float32)]
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp)/"decide.so"
            subprocess.run(["cc","-std=c11","-O2","-fPIC","-shared","-DIFORD_GATE55","-DIFORD_GATE56",
                            *["-I"+str(v) for v in includes],str(root/"tests/iford_stream56.c"),
                            "-lm","-o",str(lib)],check=True)
            from tools.codex_assets.iford_chain56 import ct,FLOAT,INT,torch
            from tools.codex_assets.iford_mine56 import heads,predict,primary_features
            fn = ct.CDLL(str(lib)).proposals56
            fn.argtypes = [ct.c_int,FLOAT,INT]
            fn.restype = None
            frames = np.random.default_rng(56).normal(0,3,(2048,9)).astype(np.float32)
            words = np.zeros(len(frames),np.int32)
            fn(len(frames),frames,words)
            data = primary_features(torch.from_numpy(frames))[2]
            scores = predict(heads()["primary"],data)
            expected = np.where(scores.max(1)>=.35,scores.argmax(1)+1,0)
            np.testing.assert_array_equal(words[1:],expected)
            self.assertEqual(set(words),{0,1,2})
            out = run_chain(lib,*inputs,lambda b:[[0.,0.],[0.,0.]])
            self.assertEqual(out[-1,1:3].tolist(),[2,1])
            self.assertFalse(out[:,0].any())
            out = run_chain(lib,*inputs,lambda b:[[0.,.9],[0.,0.]])
            self.assertEqual(out[-1,0],2)
            with self.assertRaises(ValueError):
                run_chain(lib,*inputs,lambda b:[[0.,2.],[0.,0.]])
            z[:2,10] = 12
            out = run_chain(lib,*inputs,lambda b:self.fail("strong match must bypass verifier"))
            self.assertEqual(out[-1,0],2)
            self.assertFalse(out[:,2].any())
