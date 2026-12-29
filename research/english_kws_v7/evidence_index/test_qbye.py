from copy import deepcopy
import hashlib
import importlib.util
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import qbye
import contrast
import relational
import acoustic_units
import lattice_ctc
import lattice_diagnostics
import batched_lattice
import shared_units
import dense_phone
import open_ctc
import phone_probe


class QbyeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        q = np.array([[1., 0.], [0., 1.], [1., 0.]])
        assets = {"query": q, "own": q * 2., "alt": -q}
        entries = []
        for name, x in assets.items():
            file = self.root / (name + ".npy"); np.save(file, x)
            entries.append({"id": name, "path": file.name,
                            "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
        self.m = {"schema": qbye.SCHEMA, "features": entries,
                  "comparisons": [{"id": "1", "query": "query", "own": ["own"],
                                   "alternate": ["alt"], "region": "full"}]}

    def test_relative(self):
        r = qbye.run(self.m, self.root)
        self.assertTrue(r["rows"][0]["intended_closer"]); self.assertEqual(r["unique_comparisons"], 2)

    def test_all_regions(self):
        for region in qbye.REGIONS - {"duration"}:
            x = deepcopy(self.m); x["comparisons"][0]["region"] = region
            self.assertTrue(qbye.run(x, self.root)["rows"][0]["intended_closer"])

    def test_duration(self):
        x = deepcopy(self.m); x["comparisons"][0]["region"] = "duration"
        self.assertFalse(qbye.run(x, self.root)["rows"][0]["intended_closer"])

    def test_self(self):
        self.m["comparisons"][0]["own"] = ["query"]
        with self.assertRaisesRegex(ValueError, "self-reference"):
            qbye.run(self.m, self.root)

    def test_collision(self):
        self.m["features"][1]["path"] = self.m["features"][0]["path"]
        self.m["features"][1]["sha256"] = self.m["features"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "collision"):
            qbye.run(self.m, self.root)

    def test_hash(self):
        self.m["features"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            qbye.run(self.m, self.root)

    def test_traversal(self):
        self.m["features"][0]["path"] = "../query.npy"
        with self.assertRaisesRegex(ValueError, "noncanonical"):
            qbye.run(self.m, self.root)

    def test_nonfinite(self):
        p = self.root / "query.npy"; np.save(p, np.full((3, 2), np.nan))
        self.m["features"][0]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "invalid feature array"):
            qbye.run(self.m, self.root)


class ContrastTests(unittest.TestCase):
    def test_pair_antisymmetry(self):
        x = np.tile([1., 0.], (6, 1)); y = np.tile([0., 1.], (9, 1))
        for method in ("mean", "aligned"):
            a = contrast.paired_direction(x, y, "mid", method)
            b = contrast.paired_direction(y, x, "mid", method)
            np.testing.assert_allclose(a, -b, atol=1e-12)
            np.testing.assert_allclose(np.linalg.norm(a), 1.)

    def test_path_ends_and_monotonicity(self):
        x = contrast.frameunit(np.tile([1., 0.], (3, 1)))
        y = contrast.frameunit(np.tile([1., 0.], (5, 1)))
        i, j = contrast.dtw_path(x, y)
        self.assertEqual((i[0], j[0], i[-1], j[-1]), (0, 0, 2, 4))
        self.assertTrue(np.all(np.diff(i) >= 0) and np.all(np.diff(j) >= 0))
        self.assertTrue(np.all(np.diff(i)+np.diff(j) >= 1))

    def test_equal_source_not_row_weight(self):
        a = np.array([1., 0.]); b = np.array([0., 1.])
        got = contrast.equal_source_direction([[a] * 10, [b]])
        np.testing.assert_allclose(got, np.array([1., 1.]) / np.sqrt(2))

    def test_midpoint_single_clip(self):
        w, t = contrast.fit_midpoint([
            [(np.array([2., 0.]), np.array([0., 0.]))],
            [(np.array([3., 0.]), np.array([1., 0.]))]])
        self.assertAlmostEqual(t, 1.5)
        self.assertGreater(contrast.signed_margin(np.array([2., 5.]), w, t), 0)
        self.assertLess(contrast.signed_margin(np.array([1., -4.]), w, t), 0)

    def test_unidentifiable_abstain(self):
        with self.assertRaisesRegex(ValueError, "unidentifiable"):
            contrast.fit_midpoint([[(np.ones(2), np.ones(2))]])

    def test_empty_and_nonfinite(self):
        with self.assertRaises(ValueError):
            contrast.frameunit(np.array([[np.nan, 1.]]))
        with self.assertRaises(ValueError):
            contrast.single_window(np.ones((1, 2)), "last", "plain")
        with self.assertRaises(ValueError):
            contrast.single_window(np.ones((4, 2)), "full", "local-minus-full")


    def test_nuisance_projection(self):
        w, rank = contrast.remove_nuisance([1., 2., 1.], [[0., 0., 1.], [0., 0., 2.]])
        self.assertEqual(rank, 1)
        np.testing.assert_allclose(w, np.array([1., 2., 0.])/np.sqrt(5), atol=1e-10)
        with self.assertRaisesRegex(ValueError, "unidentifiable"):
            contrast.remove_nuisance([0., 1.], [[0., 2.]])

    def test_early_anchor(self):
        x = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
        np.testing.assert_allclose(contrast.early_anchor(x), np.array([-1., 1.])/np.sqrt(2), atol=1e-10)


    def test_renderer_midpoint_equal_lexical_group(self):
        w = np.array([1., 0.])
        a = (np.array([3., 0.]), np.array([1., 0.]))
        b = (np.array([7., 0.]), np.array([5., 0.]))
        self.assertAlmostEqual(contrast.renderer_midpoint(w, [[a]*9, [b]]), 4.)
        with self.assertRaises(ValueError):
            contrast.renderer_midpoint(w, [])


class RelationalTests(unittest.TestCase):
    def test_cross_renderer_lexical_mask(self):
        m=relational.gram_mask(["a","b","a","c"], ["x","y","z","x"])
        self.assertTrue(m[0,1]);self.assertFalse(m[0,2]);self.assertFalse(m[0,3])
        self.assertFalse(m[1,0]); self.assertTrue(m[2,3])
        with self.assertRaises(ValueError):
            relational.gram_mask(["a","a"],["x","y"])

    def test_numpy_padding_invariant_and_pair_flip(self):
        x=np.array([[[1.,0.],[0.,1.],[9.,9.]], [[0.,1.],[1.,1.],[8.,3.]]])
        r=relational.numpy_directions(x,np.array([2,2]),np.array([[0,1]]))
        x[:,2,:]=-123.
        z=relational.numpy_directions(x,np.array([2,2]),np.array([[1,0]]))
        np.testing.assert_allclose(r,-z,atol=1e-10)

    def test_invalid_pair(self):
        x=np.ones((2,2,3))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            relational.numpy_directions(x,np.array([2,2]),np.array([[0,0]]))


class AcousticUnitTests(unittest.TestCase):
    def test_balanced_source_weights(self):
        x=np.array([[1.,0.],[0.,1.]])
        z,w=acoustic_units.balanced_frames([x,x,x[:1]],["one","one","two"])
        self.assertEqual(z.shape,(5,2))
        self.assertAlmostEqual(w[:4].sum(),0.5);self.assertAlmostEqual(w[4],0.5)

    def test_deterministic_clusters(self):
        x=np.array([[1.,0.],[.9,.1],[0.,1.],[.1,.9]])
        a=acoustic_units.fit_spherical(x,np.ones(4),2,42,5)
        b=acoustic_units.fit_spherical(x,np.ones(4),2,42,5)
        np.testing.assert_array_equal(a,b)
        y=acoustic_units.assign(x,a)
        self.assertEqual(y[0],y[1]);self.assertEqual(y[2],y[3]);self.assertNotEqual(y[0],y[2])

    def test_collapsed_units(self):
        a=acoustic_units.collapse(np.array([0,0,1,1,0,3]))
        np.testing.assert_array_equal(a,[1,2,1,4])
        self.assertTrue(acoustic_units.ctc_feasible(a,4))
        self.assertFalse(acoustic_units.ctc_feasible(np.array([1,1]),2))
        self.assertEqual(acoustic_units.edit_ratio(a,a),0.)
        self.assertAlmostEqual(acoustic_units.edit_ratio([1,2],[1,3]),.5)

    def test_bad_units(self):
        with self.assertRaises(ValueError):
            acoustic_units.collapse(np.array([-1,0]))
        with self.assertRaises(ValueError):
            acoustic_units.histogram(np.array([8]),4)


    def test_nearest_frame_boundary(self):
        i,t=acoustic_units.nearest_teacher_frames(np.array([3,7,9]),8)
        np.testing.assert_array_equal(i,[1,2,3,4,5,6])
        np.testing.assert_array_equal(t,[3,3,7,7,9,9])
        with self.assertRaises(ValueError):
            acoustic_units.nearest_teacher_frames(np.array([0,1]),4)


    def test_parallel_canonical(self):
        a=np.array([[1.,0.],[0.,1.],[0.,1.]])
        b=np.array([[1.,0.],[1.,0.],[0.,1.]])
        c=np.array([[1.,0.],[0.,1.]])
        mean,aligned,ref,lengths=acoustic_units.parallel_canonical([a,b,c])
        self.assertEqual(ref,0);self.assertEqual(mean.shape,(3,2))
        self.assertTrue(all(q.shape==mean.shape for q in aligned))
        np.testing.assert_allclose(mean,np.mean(aligned,axis=0))

    def test_nuisance_projection(self):
        canonical=np.array([[1.,0.],[1.,0.]])
        aligned=[canonical+np.array([0.,1.]),canonical-np.array([0.,1.])]
        basis,vals=acoustic_units.nuisance_basis([(canonical,aligned)],1)
        self.assertAlmostEqual(float(abs(basis[0,1])),1.)
        out=acoustic_units.project_features(np.array([[1.,2.]]),basis)
        np.testing.assert_allclose(out,[[1.,0.]],atol=1e-6)


    def test_euclidean_not_cosine(self):
        c=np.array([[2.,0.],[10.,0.]])
        self.assertEqual(int(acoustic_units.euclidean_assign(np.array([[9.,0.]]),c)[0]),1)

    def test_fixed_asset_reject_untrusted_bytes(self):
        with self.assertRaisesRegex(ValueError,"unregistered"):
            acoustic_units.fixed_hubert_l9_centers(b"bad")


    def test_rank_posteriors_fixed_tie_order(self):
        a=np.array([[3.,3.,2.,1.]])
        q=acoustic_units.rank_posteriors(a,4)
        np.testing.assert_allclose(q,[[.4,.3,.2,.1]],atol=1e-7)
        np.testing.assert_allclose(acoustic_units.rank_posteriors(a,1),[[1.,0.,0.,0.]])


class SoftLatticeTests(unittest.TestCase):
    def test_exhaustive_one_label(self):
        p=np.array([[.2,.5,.3],[.3,.6,.1]])
        # weighted probability that CTC collapses to 1 or 2 (not both)
        want=.7*(.5*.6+.5*.3+.2*.6)+.3*(.3*.1+.3*.3+.2*.1)
        got=lattice_ctc.exhaustive_probability(p,np.array([[1,2]]),np.array([[.7,.3]]))
        self.assertAlmostEqual(got,want)

    def test_repeat_needs_blank(self):
        p=np.array([[.2,.8],[.3,.7]])
        self.assertEqual(lattice_ctc.exhaustive_probability(p,np.array([[1],[1]]),np.ones((2,1))),0.)

    def test_run_distributions(self):
        s=np.array([[3.,2.,1.,0.],[4.,2.,1.,0.],[1.,4.,3.,0.]])
        ids,w,hard=lattice_ctc.run_distributions(s)
        np.testing.assert_array_equal(hard,[1,2])
        np.testing.assert_allclose(w.sum(1),np.ones(2),atol=1e-6)
        self.assertEqual(ids.shape,(2,4))



class LatticePosteriorTests(unittest.TestCase):
    def test_rank_posterior_exact_enumeration(self):
        p=np.array([[.2,.5,.3],[.3,.6,.1],[.4,.2,.4],[.2,.4,.4]])
        ids=np.array([[1,2],[1,2]]);w=np.array([[.7,.3],[.4,.6]])
        mass,z=lattice_diagnostics.rank_mass(np.log(p),ids,w)
        want=np.zeros_like(w);tot=0.
        for path in itertools.product(range(p.shape[1]),repeat=len(p)):
            y=[v for i,v in enumerate(path) if v and (i==0 or v!=path[i-1])]
            if len(y)!=len(ids):continue
            support=[np.flatnonzero(ids[i]==v) for i,v in enumerate(y)]
            if any(not len(x) for x in support):continue
            slots=[int(x[0]) for x in support]
            weight=np.prod([p[t,v] for t,v in enumerate(path)])*np.prod([w[j,k] for j,k in enumerate(slots)])
            for j,k in enumerate(slots):want[j,k]+=weight
            tot+=weight
        np.testing.assert_allclose(mass,want/tot,atol=1e-12)
        self.assertAlmostEqual(np.exp(-z),lattice_ctc.exhaustive_probability(p,ids,w))
    def test_rank_prior_not_posterior(self):
        p=np.array([[.02,.05,.90,.02,.01]])
        mass,z=lattice_diagnostics.rank_mass(np.log(p),np.array([[1,2,3,4]]),np.array([[.4,.3,.2,.1]]))
        self.assertAlmostEqual(mass[0,1],.27/.295)
        self.assertGreater(mass[0,1],.9)
    def test_rank_mass_impossible(self):
        with self.assertRaisesRegex(ValueError,"no valid"):
            lattice_diagnostics.rank_mass(np.log(np.array([[.5,.5],[.5,.5]])),np.array([[1],[1]]),np.ones((2,1)))


@unittest.skipUnless(importlib.util.find_spec("torch"),"Torch optional; run in pinned local research environment")
class BatchedLatticeTests(unittest.TestCase):
    def test_mixed_lengths_scalar_hard_and_padding(self):
        import torch
        from torch.nn import functional as F
        # Fixture uses exact integer lengths with poisoned ignored target padding.
        B,T,C,J,S=4,9,5,4,2
        logits=torch.randn(B,T,C,dtype=torch.float64,generator=torch.Generator().manual_seed(155001),requires_grad=True)
        il=torch.tensor([3,9,6,7]);tl=torch.tensor([2,4,3,1])
        a=torch.tensor([[[1,2],[1,2],[99,99],[99,99]],[[1,2],[2,3],[3,4],[1,4]],[[2,1],[2,1],[2,1],[99,99]],[[3,4],[99,99],[99,99],[99,99]]])
        w=torch.rand(B,J,S,dtype=torch.float64,generator=torch.Generator().manual_seed(155002));w=w/w.sum(-1,keepdim=True)
        w[torch.arange(J)[None,:]>=tl[:,None]]=float('nan');w.requires_grad_()
        lp=logits.log_softmax(-1);v=batched_lattice.batch_lattice_nll(lp,a,w,il,tl)
        single=torch.stack([lattice_ctc.torch_lattice_nll(lp[i,:il[i]],a[i,:tl[i]],w[i,:tl[i]]) for i in range(B)])
        g=torch.autograd.grad(v.sum(),logits,retain_graph=True)[0];gs=torch.autograd.grad(single.sum(),logits,retain_graph=True)[0]
        torch.testing.assert_close(v,single,atol=1e-10,rtol=0)
        torch.testing.assert_close(g,gs,atol=1e-10,rtol=0)
        self.assertTrue((g[torch.arange(T)[None,:]>=il[:,None]]==0).all())
        self.assertIsNone(torch.autograd.grad(v.sum(),w,allow_unused=True)[0])
        hard=a[:,:,:1].clone();hard[torch.arange(J)[None,:]>=tl[:,None]]=0
        l=logits.detach().clone().requires_grad_();ll=l.log_softmax(-1)
        h=batched_lattice.batch_lattice_nll(ll,hard,torch.ones_like(hard,dtype=ll.dtype),il,tl)
        ref=F.ctc_loss(ll.transpose(0,1),torch.cat([hard[i,:tl[i],0] for i in range(B)]),il,tl,reduction='none')
        hg=torch.autograd.grad(h.sum(),l,retain_graph=True)[0];rg=torch.autograd.grad(ref.sum(),l)[0]
        torch.testing.assert_close(h,ref,atol=1e-10,rtol=0)
        torch.testing.assert_close(hg,rg,atol=1e-10,rtol=0)
    def test_infeasible_and_bad_lengths_fail_closed(self):
        import torch
        lp=torch.zeros(1,2,3).log_softmax(-1)
        a=torch.tensor([[[1],[1]]]);w=torch.ones_like(a,dtype=lp.dtype)
        with self.assertRaisesRegex(ValueError,"no valid"):
            batched_lattice.batch_lattice_nll(lp,a,w,torch.tensor([2]),torch.tensor([2]))
        with self.assertRaisesRegex(ValueError,"invalid lengths"):
            batched_lattice.batch_lattice_nll(lp,a,w,torch.tensor([3]),torch.tensor([2]))



class SharedUnitTests(unittest.TestCase):
    def test_shared_sequence_source_exclusion(self):
        a=np.array([[1.,0.],[1.,0.],[0.,1.]])
        b=np.array([[0.,1.],[0.,1.],[1.,0.]])
        features={k:{s:np.repeat(v,i+1,axis=0) for i,s in enumerate(('a','b','c'))} for k,v in [('x',a),('y',b)]}
        lengths={k:{s:12 for s in features[k]} for k in features}
        r=shared_units.shared_targets_and_retrieval(features,np.eye(2),lengths)
        np.testing.assert_array_equal(r['targets']['x'],[1,2])
        np.testing.assert_array_equal(r['targets']['y'],[2,1])
        self.assertEqual(r['unique'],2)
        self.assertEqual(r['feasible'],6)
        self.assertTrue(all(v==dict(n=2,raw=2,canonical=2) for v in r['matches'].values()))
    def test_incomplete_roster(self):
        a=np.eye(2)
        with self.assertRaisesRegex(ValueError,"incomplete"):
            shared_units.shared_targets_and_retrieval({'x':{'a':a,'b':a,'c':a},'y':{'a':a,'b':a}},a,{'x':dict(a=3,b=3,c=3),'y':dict(a=3,b=3)})



class DensePhoneTests(unittest.TestCase):
    def test_open_score_against_exhaustive_paths(self):
        rng=np.random.default_rng(160001)
        for T in range(1,6):
            lp=np.log(rng.dirichlet(np.ones(3),T));mins=np.array([1,2,3])
            vals=[]
            for path in itertools.product(range(3),repeat=T):
                runs=[(c,len(list(g))) for c,g in itertools.groupby(path)]
                if all(n>=mins[c] for c,n in runs):vals.append(sum(lp[t,c] for t,c in enumerate(path)))
            seg,val=dense_phone.open_decode(lp,mins)
            self.assertAlmostEqual(val,max(vals),places=11)
            self.assertEqual(seg[0][1],0);self.assertEqual(seg[-1][2],T)
            self.assertTrue(all(b-a>=mins[c] for c,a,b in seg))
    def test_conditional_optional_silence_bruteforce(self):
        p=np.array([[.2,.5,.3],[.3,.6,.1],[.4,.2,.4],[.2,.4,.4]])
        lp=np.log(p);mins=np.array([1,2,1])
        wanted={(1,2),(0,1,2),(1,2,0),(0,1,2,0)}
        vals=[]
        for path in itertools.product(range(3),repeat=len(p)):
            runs=[(c,len(list(g))) for c,g in itertools.groupby(path)]
            if tuple(c for c,_ in runs) in wanted and all(n>=mins[c] for c,n in runs):
                vals.append(sum(lp[t,c] for t,c in enumerate(path)))
        self.assertAlmostEqual(dense_phone.conditional_score(lp,mins,[[0],[1],[2],[0]],optional=(0,3)),max(vals),places=11)
    def test_dense_no_blank_or_impossible(self):
        lp=np.log(np.array([[.5,.5],[.5,.5]]));m=np.array([3,3])
        self.assertEqual(dense_phone.conditional_score(lp,m,[[0],[1]]),-np.inf)
        with self.assertRaisesRegex(ValueError,"no open path"):dense_phone.open_decode(lp,m)
        with self.assertRaisesRegex(ValueError,"bad labels"):dense_phone.conditional_score(lp,np.ones(2,dtype=int),[[0,0]])



class OpenCTCTests(unittest.TestCase):
    def test_prefix_beam_all_paths(self):
        p=np.array([[.3,.5,.2],[.4,.2,.4],[.1,.6,.3],[.5,.2,.3]])
        want={}
        for path in itertools.product(range(3),repeat=len(p)):
            y=tuple(c for i,c in enumerate(path) if c and (i==0 or c!=path[i-1]))
            want[y]=want.get(y,0.)+np.prod([p[i,c] for i,c in enumerate(path)])
        got=dict(open_ctc.prefix_beam(np.log(p),beam=128))
        self.assertEqual(set(got),set(want))
        for key,score in got.items():self.assertAlmostEqual(np.exp(score),want[key],places=12)
    def test_prefix_requires_blank_for_repeated(self):
        p=np.array([[.01,.99],[.99,.01],[.01,.99]])
        pred,z=open_ctc.prefix_beam(np.log(p),beam=8)[0]
        self.assertEqual(pred,(1,1))
        with self.assertRaises(ValueError):open_ctc.prefix_beam(np.log(p),beam=0)



@unittest.skipUnless(importlib.util.find_spec("torch"),"Torch optional; local readout test")
class PhoneProbeTests(unittest.TestCase):
    def test_shape_ctc_and_no_pad_gradient(self):
        import torch
        a,l=phone_probe.pack_features([np.eye(3,dtype=np.float32),np.eye(3,dtype=np.float32)[:2]])
        self.assertEqual(tuple(a.shape),(2,3,3))
        h=phone_probe.build_head(3,4,hidden=5);z=h(a);z.retain_grad()
        v=phone_probe.ctc_nll(z,l,[[1,2],[2]])
        self.assertTrue(torch.isfinite(v).all());v.sum().backward()
        self.assertTrue((z.grad[1,2]==0).all())
        self.assertTrue(torch.isfinite(h[0].weight.grad).all())
    def test_bad_target_fails_closed(self):
        import torch
        z=torch.zeros(1,2,3)
        with self.assertRaisesRegex(ValueError,"infeasible"):
            phone_probe.ctc_nll(z,torch.tensor([2]),[[1,1]])
        with self.assertRaisesRegex(ValueError,"invalid target"):
            phone_probe.ctc_nll(z,torch.tensor([2]),[[0]])


if __name__ == "__main__":
    unittest.main()
