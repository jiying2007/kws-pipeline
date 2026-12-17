import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_r7_review as review, npu_r9_distill as kd, npu_pcm
from tools.codex_assets.npu_r9_stress import compare_events


class ChallengeTest(unittest.TestCase):
    def test_annotations_count_misses_and_negative_time(self):
        from tools.codex_assets.iford_events import labeled
        data={"qivw":[],"kws":[[10,0],[14,0],[15,1],[20,0],[50,1]]}
        spans=[[0,20,0],[20,30,-1],[30,40,0]]
        out=labeled(data,spans)
        self.assertEqual(out["qivw"]["by_slot"][0]["miss_rate"],1)
        self.assertEqual(out["kws"]["by_slot"][0],
                         dict(attempts=2,hits=1,wrong=1,duplicates=1,miss_rate=.5))
        self.assertEqual(out["kws"]["false_events"],1)
        self.assertEqual(out["kws"]["unscored_events"],1)
        self.assertIsNone(out["kws"]["by_slot"][1]["miss_rate"])
        with self.assertRaises(ValueError):
            labeled(data,[[0,3,1],[2,10,0]])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_history_uses_valid_training_frames(self):
        import torch
        from tools.codex_assets.iford_six import history_batch
        x = torch.full((2,20,32),float("nan"))
        x[0,:4,:]=1
        x[1,:7,:]=2
        def draw():
            return history_batch(torch,x,[4,7],3,torch.Generator().manual_seed(1212))
        observed = draw()
        self.assertEqual(tuple(observed.shape),(3,254,32))
        self.assertTrue(torch.isfinite(observed).all())
        self.assertTrue(torch.equal(draw(),observed))
        self.assertEqual(observed.unique().tolist(),[0.,1.,2.])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_pause_probe_and_gain_are_block_causal(self):
        import numpy as np
        from tools.codex_assets.iford_continuous import BLOCK, level_probe, pause_cuts
        quiet = bytes(BLOCK*12)
        voice = np.full(640,1000,dtype="<i2").tobytes()
        peak = np.full(640,-32768,dtype="<i2").tobytes()
        self.assertEqual(pause_cuts(quiet+voice+voice),[24])
        self.assertEqual(pause_cuts(quiet[BLOCK:]+voice),[])
        self.assertEqual(level_probe(quiet,6000),quiet)
        joined = level_probe(quiet+voice+peak,6000)
        self.assertEqual(joined[:-BLOCK],level_probe(quiet+voice,6000))
        self.assertEqual(len(joined),14*BLOCK)
        self.assertTrue((np.frombuffer(joined[-BLOCK:],"<i2")==-32000).all())
        with self.assertRaises(ValueError):
            level_probe(voice[:-2],6000)

    def test_continuous_clip_boundaries(self):
        from tools.codex_assets.iford_continuous import BLOCK, TAIL, pack, split, metrics
        raw, spans = pack([("a",1,b"ab"), ("b",0,bytes(BLOCK))])
        self.assertEqual(len(raw)+TAIL*BLOCK,2*(TAIL+1)*BLOCK)
        row = dict(hit_blocks=[TAIL,TAIL+1],events=[1,2],confirm_blocks=[TAIL])
        entries = split(row,spans)
        self.assertEqual([r["events"] for r in entries],[[1],[2]])
        self.assertEqual(metrics(entries)["false_events"],1)
        self.assertEqual(metrics(entries)["checks"],1)
        with self.assertRaises(ValueError):
            split(dict(row,hit_blocks=[0,spans[-1][1]]),spans)
        with self.assertRaises(ValueError):
            pack([("bad",1,b"x")])

    def test_board_callback_pairs(self):
        from tools.codex_assets.iford_events import compare
        streams = {"kws":[[500,0],[1000,1]],"qivw":[[0,0],[550,0],[1600,1]]}
        result = compare(streams,500)
        self.assertEqual(result["小窝小窝"],dict(qivw=2,kws=1,paired=1,qivw_only=1,kws_only=0))
        self.assertEqual(result["你好小窝"]["paired"],0)
        self.assertEqual(compare(streams,600)["你好小窝"]["paired"],1)
        with self.assertRaises(ValueError):
            compare({"kws":[],"qivw":[[0,2]]},1000)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_word_pool_is_causal(self):
        import numpy as np
        from tools.codex_assets.iford_acoustic import pool
        x = np.zeros((52,6),np.float32)
        x[:,0] = 16
        x[3,4] = 17
        y = pool(np,x)
        self.assertEqual(y.shape,(52,48))
        self.assertTrue((y[:3]==-1).all())
        self.assertEqual(y[3,-1],0)
        self.assertEqual(y[50,3],0)
        self.assertTrue((y[51]==-1).all())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_repeat_weak_vowel(self):
        import numpy as np
        from tools.codex_assets.iford_repeat import collect, XIAO, WO
        rows = np.zeros((20,2601))
        rows[[0,10],XIAO] = rows[15,WO] = 4
        rows[:,0] = 2
        rows[5,0], rows[5,WO], rows[5,955] = 6, 5, 1
        self.assertEqual(collect(np,rows), [4,-1,4])
        rows[10,XIAO] = 0
        self.assertIsNone(collect(np,rows))

    def test_greedy_without_special_rules(self):
        from tools.codex_assets.iford_cascade import greedy_words
        self.assertEqual(greedy_words([3,3,4,0,3,4,4]), [2])
        self.assertEqual(greedy_words([3,0,3,4]), [])
        self.assertEqual(greedy_words([1,2,3,4,3,4]), [1,2])

    def test_voice_split_and_partial_labels(self):
        from tools.codex_assets.iford_voices import targets
        self.assertEqual(targets("cmn+m4_k1_180_0",1),[1,2,3,4])
        self.assertEqual(targets("cmn+f1_k2_150_1",2),[3,4,3,4])
        for i in range(8):
            self.assertNotIn(targets(f"cmn+m1_near_210_{i}",0), ([1,2,3,4],[3,4,3,4]))
        for name in ("cmn+f2_k2_180_0","cmn+m3_k2_180_0","cmn+m4_k2_185_0","cmn+f4_k1_150_0"):
            with self.assertRaises(ValueError):
                targets(name,2)

    def test_equal_totals_can_hide_new_false_alarms(self):
        a = [dict(pcm=str(i), name="stress", label=k, events=[[1, 1]] if i%2 else [])
             for i, k in enumerate((0, -1, 1, 1))]
        b = [dict(r, events=[] if r["events"] else [[1, 1]]) for r in a]
        self.assertEqual(compare_events(a, b),
                         dict(new_false=[0], removed_false=[1], recovered=[2], lost=[3]))
        with self.assertRaises(ValueError):
            compare_events(a, b[::-1])


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
class TargetTest(unittest.TestCase):
    def test_quantized_trunk_restores_weights_and_hooks(self):
        import torch
        from tools.codex_assets.iford_six import quantized_trunk
        net = torch.nn.Sequential(*(torch.nn.Linear(4,4) for _ in range(16)))
        x = torch.ones(3,4)
        before = net(x).detach()
        quantized_trunk(torch,net,x).sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in net.parameters()))
        with self.assertRaises(RuntimeError):
            quantized_trunk(torch,net,torch.ones(3,5))
        self.assertTrue(all(not m._forward_pre_hooks and not m._forward_hooks for m in net))
        torch.testing.assert_close(net(x),before)

    def test_trace_onsets_separates_adjacent_tokens_and_blank(self):
        import numpy as np
        from tools.codex_assets.iford_cascade import proposal_onsets
        x = np.eye(5)[[3, 3, 4, 0, 4]]
        starts = proposal_onsets(x, [0, 0, 1, 0, 0])
        self.assertEqual([(i, k, flag) for i,k,_,flag in starts],
                         [(0, 3, False), (2, 4, True), (4, 4, False)])
        self.assertAlmostEqual(starts[0][2], 1 / (1 + 4 / np.e))

    def test_prototype_support_and_head_qat(self):
        import torch
        from tools.codex_assets.iford_six import protected_margin, fake_int8
        centers = torch.eye(12)
        x = torch.stack([torch.zeros(12), torch.full((12,), 8.)])
        margin = torch.tensor([2., 2.], requires_grad=True)
        y = protected_margin(torch, x, fake_int8(torch, margin), centers)
        self.assertLess(y[0], 0)
        self.assertAlmostEqual(float(y[1]), 2.)
        y.sum().backward()
        torch.testing.assert_close(margin.grad, torch.ones_like(margin))
        self.assertTrue(torch.isfinite(fake_int8(torch, torch.zeros(2))).all())

    def test_six_teacher_order_and_remaining_mass(self):
        import torch
        from tools.codex_assets.iford_voices import pool_syllables
        x = torch.zeros(6, 2601)
        x[range(6), [0, 1027, 1401, 1462, 2093, 42]] = 30
        torch.testing.assert_close(pool_syllables(torch, x), torch.eye(6))
        torch.testing.assert_close(pool_syllables(torch, x * 0)[:, 5],
                                   torch.full((6,), 2596 / 2601))
        with self.assertRaises(ValueError):
            pool_syllables(torch, x[:, :-1])
        x[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            pool_syllables(torch, x)

    def test_six_stream_context_and_odd_tail(self):
        import numpy as np
        from tools.codex_assets.npu_iford import frames
        x = np.arange(15*32).reshape(15, 32)
        blocks = list(frames(x, 11))
        self.assertEqual([n for _, n in blocks], [2]*7 + [1])
        np.testing.assert_array_equal(blocks[0][0][0, 0, :11], 0)
        np.testing.assert_array_equal(blocks[-1][0][0, 0, :-1], x[3:])
        np.testing.assert_array_equal(blocks[-1][0][0, 0, -1], 0)

    def test_contrast_masks_preserve_tail_padding_and_positive(self):
        import torch
        from tools.codex_assets.iford_voices import contrast_masks
        y = torch.zeros(2, 24, 5)
        y[:,:,0] = 4
        for i,v in [(1,3),(6,4),(13,3),(18,4),(22,4)]:
            y[:,i,v] = 6
        hard, valid = contrast_masks(torch,y,torch.tensor([20,20]),[0])
        self.assertEqual(hard.nonzero().tolist(), [[0,6]])
        self.assertFalse(valid[:,20:].any())
        with self.assertRaises(ValueError):
            contrast_masks(torch,y,torch.tensor([16,16]),[0])

    def test_competition_centers_ignore_positive_samples(self):
        import torch
        from tools.codex_assets.iford_competition import prototypes, train
        x = torch.tensor([[1.,0.],[0.,1.],[-1.,-1.]])
        labels = torch.tensor([1,1,0])
        self.assertTrue(torch.equal(prototypes(torch,x,labels,2),torch.eye(2)))
        _, _, scores = train(torch,x,labels)
        self.assertTrue((scores[:2]>0).all() and scores[2]<0)
        with self.assertRaises(ValueError):
            train(torch,x,torch.ones_like(labels))

    def test_hidden_geometry_excludes_padding_and_unaligned_frames(self):
        import torch
        from tools.codex_assets.iford_voices import relation_loss, targets
        student = torch.tensor([[[1.,0.],[0.,1.],[0.,1.],[1.,1.]]], requires_grad=True)
        mentor = torch.tensor([[[1.,0.,0.],[0.,1.,0.],[1.,0.,0.],[1.,0.,0.]]])
        mask = torch.tensor([[True, False, True, False]])
        loss = relation_loss(torch, student, mentor, mask)
        self.assertAlmostEqual(loss.item(), 1.)
        loss.backward()
        self.assertEqual(student.grad[~mask].abs().sum().item(), 0)
        self.assertGreater(student.grad[mask].abs().sum().item(), 0)
        self.assertEqual(targets("cmn+f4_replace_180_3",0), [3,3,4])
        with self.assertRaises(ValueError):
            targets("cmn+m2_replace_180_3",0)

    def test_negative_peak_excludes_padding_positives_and_teacher_onsets(self):
        import torch
        from tools.codex_assets.iford_voices import negative_peaks
        scores = torch.tensor([[.5, .1], [.1, .1], [.01, .01]]).log().unsqueeze(-1)
        scores.requires_grad_()
        reference = torch.tensor([[1., 1.], [.3, 1.], [1., 1.]]).unsqueeze(-1)
        valid = torch.tensor([[True, True], [True, True], [False, False]])
        loss = negative_peaks(torch, scores, reference, valid, torch.tensor([0, 1]))
        self.assertAlmostEqual(loss.item(), .25)
        loss.backward()
        self.assertEqual(scores.grad.nonzero().tolist(), [[0, 0, 0]])
        self.assertEqual(negative_peaks(torch, scores, reference, valid, torch.tensor([2, 1])).item(), 0)

    def test_interior_hao_requires_blank_and_order(self):
        import torch
        from tools.codex_assets.iford_adapt import hao_target, HAO
        scores = torch.zeros(22,2601)
        scores[:,0] = 10
        scores[2,1027] = scores[18,1462] = 15
        scores[9,HAO] = 8
        def peak():
            return hao_target(scores,scores[:,HAO]-scores.amax(1))
        self.assertEqual(peak(),9)
        scores[9,1600] = 11
        self.assertIsNone(peak())
        scores[9,HAO] = 15
        self.assertIsNone(peak())
        scores[9,1600], scores[9,HAO], scores[18,1462] = 0,8,0
        self.assertIsNone(peak())

    def test_repeat_scope_freezes_early_layers(self):
        import torch
        net = torch.nn.Module()
        net.blocks = torch.nn.ModuleList([torch.nn.Linear(2,2) for _ in range(3)])
        net.out_proj = torch.nn.Linear(2,5)
        for depth in (2, 1, 0):
            params = kd.repeat_parameters(net, depth)
            self.assertEqual(len(params), 2*(1+depth))
            self.assertEqual([layer.weight.requires_grad for layer in net.blocks],
                             [False]*(3-depth)+[True]*depth)
        with self.assertRaises(ValueError):
            kd.repeat_parameters(net, 4)

    def test_wo_correction_bound(self):
        import torch
        from tools.codex_assets.iford_adapt import corrected_filter
        x = torch.tensor([[1.,0.],[0.,1.],[0.,2.]])
        gaps = torch.tensor([-3.,1.,0.])
        delta, losses, peak = corrected_filter(torch,x,gaps,[0],.25)
        self.assertLess(losses[1], losses[0])
        self.assertLessEqual(peak,.250001)
        self.assertAlmostEqual(float((x @ delta)[0]),.25,places=5)
        self.assertEqual(float(delta[1]),0.)
        with self.assertRaises(ValueError):
            corrected_filter(torch,x,gaps,[],1.)

    def test_repeat_alignment_orders_emissions_and_ignores_padding(self):
        import torch
        from unittest.mock import Mock
        window, session = Mock(), Mock()
        window.features.return_value = (torch.zeros(1,1,1,1).numpy(), 37)
        logits = torch.zeros(1, 2601, 1, 40)
        for frame, token in [(13,1462),(17,2093),(19,2093),(28,1462),(36,2093)]:
            logits[0,token,0,frame] = 20.
        session.run.return_value = [logits.numpy()]
        path = kd.repeat_alignment(torch, bytes(32000), window, session)
        self.assertEqual([p[0] for p in path], [1462,2093,1462,2093])
        self.assertEqual([p[1] for p in path], [4,10,26,38])
        window.features.return_value = (torch.zeros(1,1,1,1).numpy(), 36)
        self.assertFalse(kd.repeat_alignment(torch, bytes(32000), window, session))

    def test_negative_mining_ignores_padding_and_positives(self):
        import torch
        prob = torch.zeros(2, 4, 5)
        prob[0, :, 1:3] = torch.tensor([[.3, .4], [.2, .1], [.5, .5], [.4, .5]])
        prob[1, :, 1:3] = .5
        valid = torch.tensor([[True, True, True, False], [False, False, True, False]])
        labels = torch.tensor([0, 0, 1, 0])
        result = kd.negative_targets(prob, valid, labels)
        self.assertEqual([v.tolist() for v in result], [[0, 0], [0, 1], [1, 2]])
        with self.assertRaises(ValueError):
            kd.negative_targets(prob, valid, labels+1)

    def test_prefix_peaks_ignore_padding_and_suffix(self):
        import torch
        prob = torch.tensor([[[.0, .2, .3, .4, .1]], [[.0, .9, .1, .0, .0]]])
        valid = torch.tensor([[True], [False]])
        self.assertTrue(torch.equal(kd.prefix_peaks(prob, valid), prob[0, :, 1:3]))
        self.assertTrue(torch.equal(kd.prefix_peaks(prob, ~valid), prob[1, :, 1:3]))

    def test_temporal_support_and_isolation(self):
        import torch
        x = torch.zeros(15, 33, 5)
        x[..., 0] = 1
        a, b = x.clone(), x.clone()
        a[5, :, 0], a[5, :, 1] = 0, 1
        b[10:12, :, 0], b[10:12, :, 1] = 0, 1
        lengths = torch.full((33,), 15)
        labels = torch.ones(33, dtype=torch.long)
        labels[31], labels[32] = 2, 0
        for mode in ("mean", "aligned", "prefix"):
            y, valid = kd.target(torch, [x, a, b], lengths, labels, mode)
            self.assertTrue(valid.all())
            self.assertTrue(torch.allclose(y.sum(-1), torch.ones_like(y[..., 0])))
            self.assertTrue(torch.equal(y[:, :30], x[:, :30]))
            self.assertTrue(torch.equal(y[:, 32], x[:, 32]))
            self.assertEqual(y[10, 30, 1].item(), .25 if mode == "mean" else .5)
            self.assertEqual(y[11, 30, 1].item(), .25 if mode == "mean" else 0.)
            if mode == "prefix":
                self.assertTrue(torch.equal(y[:, 31], x[:, 31]))
        with self.assertRaises(ValueError):
            kd.target(torch, [x, a, b], lengths, labels, "unknown")
        with self.assertRaises(ValueError):
            kd.target(torch, [x, a, b], lengths, labels*0, "aligned")

    def test_masked_teacher(self):
        import torch
        x = torch.zeros(10, 31, 5)
        x[..., 0] = 1
        a, b = x.clone(), x.clone()
        a[8, :, 0], a[8, :, 1] = 0, 1
        b[6, :, 0], b[6, :, 1] = 0, 1
        y, valid = kd.target(torch, [x, a, b], torch.full((31,), 7),
                             torch.ones(31, dtype=torch.long), "aligned")
        self.assertFalse(valid[7:].any())
        self.assertEqual(y[6, 30, 1].item(), 0)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "optional numpy")
class ClockTest(unittest.TestCase):
    def test_legacy_and_q7_decomposition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cpu, ipu = root/"pair-r1.trace", root/"pair.trace"
            cpu.write_text("T 5\nB 0 720 0 1000 1500 300\n")
            for tag, suffix in (("Q", ""), ("Q7", " 32")):
                ipu.write_text(f"T 5\n{tag} 0 400 1 0 50 60 0{suffix}\n"
                               f"{tag} 0 720 1 2 80 40000001 30000000{suffix}\nS 10 100\n")
                hashes = {p.name: npu_pcm.sha(p.read_bytes()) for p in (ipu, cpu)}
                (root/"capture.json").write_text(json.dumps({"device_sha256": hashes}))
                with patch.object(npu_pcm, "corpus", return_value=[("full", 1, bytes(1440))]):
                    row = review.late_blocks(root, "pair")["ipu"][0]
                self.assertEqual(row["remainder_ns"], 9999921)
                if suffix:
                    self.assertEqual((row["producer_ns"], row["handoff_ns"]), (32, 48))
                else:
                    self.assertNotIn("producer_ns", row)
