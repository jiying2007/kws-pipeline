import itertools, unittest
from query_distance import dtw_distance,rank_auc
from endpoint_contract import EndpointBank,GapEndpointBank
from joint_phone_ctc import anchored_loss_gradient,joint_foil_margin
from phone_neighborhood import anchored_masses,edit_neighbors,alternatives_from_confusion,shared_focal_margin
from numpy_stream_frontend import PCM40Stream,NativeNumpyStream
from ordinary_verifier import fit_ridge_phone,phone_compatibility,fit_balanced_logistic,logistic_score,query_vector,fit_direct_linear,direct_score,query_position_features,fixed_position_score,position_margin_loss
from discriminative_ctc import contrastive_ctc,contract_log_mass_per_tick,position_log_compatibility
import numpy as np
from factorized_ctc import FactorCTC,factor_slots
from publisher_phone_contract import publisher_path
from position_contrast import position_weights,contrast,cross_text_map,paired_source_projection
from temporal_relation import posterior_relation,marginal_ctc,conditional_ctc_posterior
from numpy_pcm_fbank import mel80,stack_frames,duplicate_pair_means,causal_residual
from numpy_native_trainability import ctc_loss_gradient,logsoftmax,greedy,NativeNumpy,pack_trimmed_clock
class TestNative(unittest.TestCase):
    def test_ctc_enumeration_and_gradient(self):
        x=np.random.default_rng(4).normal(size=(4,3))
        p=logsoftmax(x)
        for y in ([1,1],[1,2],[2]):
            loss,g=ctc_loss_gradient(p,y)
            mass=sum(np.exp(sum(p[t,k] for t,k in enumerate(a))) for a in itertools.product(range(3),repeat=4) if greedy(np.eye(3)[list(a)])==y)
            self.assertAlmostEqual(np.exp(-loss),mass,places=12)
            for t,k in itertools.product(range(4),range(3)):
                q=x.copy();q[t,k]+=1e-5
                z=x.copy();z[t,k]-=1e-5
                self.assertAlmostEqual(g[t,k],(ctc_loss_gradient(logsoftmax(q),y)[0]-ctc_loss_gradient(logsoftmax(z),y)[0])/2e-5,places=7)
        with self.assertRaises(ValueError):ctc_loss_gradient(p[:2],[1,1])
    def test_clock_control(self):
        x=np.arange(3*160,dtype=float).reshape(3,160)
        a=pack_trimmed_clock(x,4);b=pack_trimmed_clock(x,2)
        np.testing.assert_array_equal(a,x[:-1])
        np.testing.assert_array_equal(b[1::2],a)
        np.testing.assert_array_equal(b[0,:80],0)
        np.testing.assert_array_equal(b[0,80:],x[0,:80])
        np.testing.assert_array_equal(b[2],np.r_[x[0,80:],x[1,:80]])
        z=x.copy();z[-1]=1e6
        np.testing.assert_array_equal(pack_trimmed_clock(z,2),b)
        with self.assertRaises(ValueError):pack_trimmed_clock(x[:1],2)
    def test_full_frequency_frontend(self):
        x=np.zeros(880,dtype=np.int16)
        a=mel80(x)
        self.assertEqual(a.shape,(4,80))
        np.testing.assert_allclose(a,np.log(np.finfo(np.float32).eps),atol=1e-6)
        np.testing.assert_array_equal(mel80(x+123),a)
        with self.assertRaises(ValueError):mel80(x.astype(float))
        f=np.arange(5*80,dtype=float).reshape(5,80)
        raw=stack_frames(f,2,True)
        dup=stack_frames(duplicate_pair_means(f),2,True)
        self.assertEqual(raw.shape,dup.shape)
        np.testing.assert_array_equal(raw[-1,80:],0)
        np.testing.assert_array_equal(dup.reshape(-1,80)[0::1][:5].reshape(-1,40,2).mean(2),f.reshape(-1,40,2).mean(2))
        self.assertFalse(np.array_equal(raw,dup))
        np.testing.assert_array_equal(stack_frames(f,4,False)[-1,40:],0)
        g=f.copy();g[3:]*=-10
        np.testing.assert_array_equal(causal_residual(f)[:3],causal_residual(g)[:3])
    def test_pcm_scaling_and_snip_edges(self):
        # Construct integer numerical fixture only, not a delivered audio asset.
        x=np.random.default_rng(42).integers(-1000,1001,size=1040,dtype=np.int16)
        a=mel80(x)
        self.assertEqual(a.shape,(5,80))
        np.testing.assert_array_equal(mel80(-x),a)
        np.testing.assert_allclose(mel80(x+100),a,atol=2e-5)
        np.testing.assert_allclose(mel80(2*x)-a,np.log(4),atol=3e-5)
        np.testing.assert_array_equal(mel80(np.r_[x,np.int16(1)]),a)
    def test_relation_permutation_gradient(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(8,4));p=logsoftmax(x)
        q=logsoftmax(rng.normal(size=(8,6)))
        self.assertLess(posterior_relation(p[:,[0,2,3,1]],p)[0],1e-28)
        loss,g=posterior_relation(p,q)
        for idx in np.ndindex(x.shape):
            a=x.copy();b=x.copy();a[idx]+=1e-5;b[idx]-=1e-5
            self.assertAlmostEqual(g[idx],(posterior_relation(logsoftmax(a),q)[0]-posterior_relation(logsoftmax(b),q)[0])/2e-5,places=7)
    def test_marginal_ctc_gradient(self):
        x=np.random.default_rng(1).normal(size=(5,4));p=logsoftmax(x);paths=[[1,1],[2,1],[1,3,2]]
        loss,g=marginal_ctc(p,paths,2)
        z=[ctc_loss_gradient(p,y)[0] for y in paths]
        self.assertAlmostEqual(np.exp(-loss*2),np.mean(np.exp(-np.array(z))),places=12)
        for idx in np.ndindex(x.shape):
            a=x.copy();b=x.copy();a[idx]+=1e-5;b[idx]-=1e-5
            self.assertAlmostEqual(g[idx],(marginal_ctc(logsoftmax(a),paths,2)[0]-marginal_ctc(logsoftmax(b),paths,2)[0])/2e-5,places=7)
        with self.assertRaises(ValueError):marginal_ctc(p,[[1],[1]])
    def test_conditional_teacher_occupancy(self):
        p=logsoftmax(np.random.default_rng(8).normal(size=(4,4)));paths=[[1,1],[1,2]]
        q=conditional_ctc_posterior(p,paths)
        truth=np.zeros_like(q);mass=0.
        for seq in itertools.product(range(4),repeat=4):
            if greedy(np.eye(4)[list(seq)]) not in paths:continue
            w=np.exp(sum(p[t,k] for t,k in enumerate(seq)));mass+=w
            for t,k in enumerate(seq):truth[t,k]+=w
        np.testing.assert_allclose(q,truth/mass,atol=1e-12)
        np.testing.assert_allclose(q.sum(1),1,atol=1e-13)
        np.testing.assert_array_equal(q[:,3],0)
    def test_position_occupancy(self):
        p=logsoftmax(np.random.default_rng(2).normal(size=(5,3)));y=[1,1]
        w=position_weights(p,y);m=np.zeros_like(w)
        for seq in itertools.product(range(3),repeat=5):
            run=[];pos=[]
            for i,k in enumerate(seq):
                if k and (i==0 or k!=seq[i-1]):run.append(k)
                if k:pos.append((i,len(run)-1))
            if run!=y:continue
            z=np.exp(sum(p[i,k] for i,k in enumerate(seq)))
            for i,j in pos:m[i,j]+=z
        np.testing.assert_allclose(w,m/m.sum(0),atol=1e-12)
    def test_cross_source_contrast_gradient(self):
        r=np.random.default_rng(2);a=r.normal(size=(6,3));b=r.normal(size=(6,3));y=np.array([1,2,1,2,3,3]);t=np.array([0,0,1,1,2,3])
        pos,ok=cross_text_map(y,t)
        self.assertTrue(ok.all());self.assertTrue(np.all(t!=t[pos]))
        loss,ga,gb=contrast(a,b,y,pos,ok)
        for which,g in [(0,ga),(1,gb)]:
            for idx in np.ndindex(a.shape):
                x=a.copy();z=b.copy();q=x if which==0 else z
                q[idx]+=1e-5;v=contrast(x,z,y,pos,ok)[0]
                q[idx]-=2e-5;u=contrast(x,z,y,pos,ok)[0]
                self.assertAlmostEqual(g[idx],(v-u)/2e-5,places=6)
    def test_hidden_gradient(self):
        rng=np.random.default_rng(11);H=2;D=2;C=3
        shapes={'conv.weight':(H,D,3),'conv.bias':(H,),'gru.weight_ih_l0':(3*H,H),'gru.weight_hh_l0':(3*H,H),'gru.bias_ih_l0':(3*H,),'gru.bias_hh_l0':(3*H,),'out.weight':(C,H),'out.bias':(C,)}
        m=NativeNumpy({k:rng.normal(0,.2,s) for k,s in shapes.items()})
        x=rng.normal(size=(2,4,D));lp,cache=m.forward(x);hgrad=rng.normal(size=(2,4,H))
        g=m.backward(np.zeros_like(lp),cache,hgrad)
        def loss():return (m.forward(x)[1][3][:,1:]*hgrad).sum()
        for k,v in m.p.items():
            for idx in np.ndindex(v.shape):
                old=v[idx];v[idx]=old+1e-5;a=loss();v[idx]=old-1e-5;b=loss();v[idx]=old
                self.assertAlmostEqual(g[k][idx],(a-b)/2e-5,places=6)
    def test_source_projection(self):
        d=np.array([[2.,1.,0.],[2.,-1.,0.],[2.,0.,0.]])
        P=paired_source_projection(d,1)
        np.testing.assert_allclose(P@P,P,atol=1e-12)
        np.testing.assert_allclose(P@d.mean(0),0,atol=1e-12)
        Q=paired_source_projection(d,2)
        np.testing.assert_allclose(Q@d.T,0,atol=1e-12)
        rng=np.random.default_rng(17);h=rng.normal(size=(5,3));w=rng.normal(size=(4,3))
        np.testing.assert_allclose((h@P)@w.T,h@(w@P).T,atol=1e-12)
        with self.assertRaises(ValueError):paired_source_projection(np.zeros((4,3)),1)
    def test_publisher_contract(self):
        u={k:i+1 for i,k in enumerate(('ɹ','m','v','b','s','z','ə','ɡ','d͡ʒ','t͡ʃ'))}
        y=[u[k] for k in ('ə','ɹ','ɡ','d͡ʒ','t͡ʃ','v')]
        self.assertEqual(publisher_path(['ɚ','g','ʤ','ʧ','v'],u,[y],6),y)
        with self.assertRaises(ValueError):publisher_path(['ɚ','g','ʤ','ʧ','b'],u,[y],6)
        with self.assertRaises(ValueError):publisher_path(['?'],u,[y],6)
        with self.assertRaises(ValueError):publisher_path(['m','m'],u,[[u['m'],u['m']]],2)
    def test_factorized_ctc_exact_union(self):
        r=[[[1,2],[1,3]],[[2],[1,3]],[[2]],[[1,2],[1,2],[3]]]
        g=FactorCTC(r,4);paths=sorted({p for a in r for p in itertools.product(*a)})
        self.assertEqual(g.path_count,len(paths))
        self.assertEqual(g.max_min_ticks,max(len(y)+sum(a==b for a,b in zip(y,y[1:])) for y in paths))
        x=np.random.default_rng(2).normal(size=(6,4));p=logsoftmax(x)
        a,da=g.loss_gradient(p,1);b,db=marginal_ctc(p,paths,1)
        self.assertAlmostEqual(a,b,places=12);np.testing.assert_allclose(da,db,atol=1e-12)
        for idx in np.ndindex(x.shape):
            v=x.copy();w=x.copy();v[idx]+=1e-5;w[idx]-=1e-5
            self.assertAlmostEqual(da[idx],(g.loss_gradient(logsoftmax(v),1)[0]-g.loss_gradient(logsoftmax(w),1)[0])/2e-5,places=7)
        for y in paths:self.assertTrue(g.exact(y));self.assertEqual(g.min_edit(y),0)
        with self.assertRaises(ValueError):g.loss_gradient(p[:2])
        with self.assertRaises(ValueError):g.loss_gradient(p+1)
        # Check min-edit lattice readout against explicit union for a nonmember.
        def edit(a,b):
            x=list(range(len(b)+1))
            for k in a:
                y=[x[0]+1]
                for j,v in enumerate(b):y.append(min(x[j+1]+1,y[-1]+1,x[j]+(k!=v)))
                x=y
            return x[-1]
        pred=[3,3,2,1]
        self.assertEqual(g.min_edit(pred),min(edit(pred,y) for y in paths))
    def test_factorized_rectangular_contract(self):
        u={'a':1,'b':2,'c':3};m={'X':[['a','b'],['a','c']], 'Y':[['b']]}
        r=factor_slots([['X','Y'],['Y']],m,u);self.assertEqual(FactorCTC(r,4).path_count,3)
        with self.assertRaises(ValueError):factor_slots([['X']],{'X':[['a','a'],['b','b']]},u)
    def test_query_dtw_exact(self):
        rng=np.random.default_rng(22)
        for n,m in ((2,3),(5,4),(1,1),(1,5)):
            a=rng.normal(size=(n,3));b=rng.normal(size=(m,3))
            c=np.clip(1-(a/np.linalg.norm(a,axis=1)[:,None])@(b/np.linalg.norm(b,axis=1)[:,None]).T,0,2)
            d=np.full((n+1,m+1),np.inf);d[0,0]=0
            for i in range(1,n+1):
                for j in range(1,m+1):d[i,j]=c[i-1,j-1]+min(d[i-1,j],d[i,j-1],d[i-1,j-1])
            self.assertAlmostEqual(dtw_distance(a,b),d[-1,-1]/(n+m),places=13)
            self.assertAlmostEqual(dtw_distance(a,b),dtw_distance(b,a),places=13)
        self.assertAlmostEqual(dtw_distance(np.eye(3),np.eye(3)),0.)
        with self.assertRaises(ValueError):dtw_distance(np.ones((2,2)),np.ones((2,3)))
    def test_query_auc_ties(self):
        self.assertEqual(rank_auc([1,2],[1,3]),.375)
        with self.assertRaises(ValueError):rank_auc([], [1])
    def test_discriminative_ctc_gradient(self):
        x=np.random.default_rng(64).normal(size=(6,4))
        a,b=[[1,1],[2,1]],[[1,2],[3,1]]
        p=logsoftmax(x);loss,d=contrastive_ctc(p,a,b)
        for idx in np.ndindex(x.shape):
            u=x.copy();v=x.copy();u[idx]+=1e-5;v[idx]-=1e-5
            self.assertAlmostEqual(d[idx],(contrastive_ctc(logsoftmax(u),a,b)[0]-contrastive_ctc(logsoftmax(v),a,b)[0])/2e-5,places=7)
        self.assertAlmostEqual(contrastive_ctc(p,a,b,weight=0)[0],marginal_ctc(p,a)[0])
        with self.assertRaises(ValueError):contrastive_ctc(p,a,a)
    def test_contract_log_mass_exact(self):
        p=logsoftmax(np.random.default_rng(56).normal(size=(6,4)))
        y=[[1,1],[2,3],[1,2,3]]
        self.assertAlmostEqual(contract_log_mass_per_tick(p,y),-marginal_ctc(p,y,reference_length=1)[0]/len(p),places=12)
        q=p[:2];a=contract_log_mass_per_tick(q,[[1],[1,1]])
        self.assertAlmostEqual(a,contract_log_mass_per_tick(q,[[1]])-np.log(2)/2,places=12)
        self.assertEqual(contract_log_mass_per_tick(q,[[1,1]]),-np.inf)
        with self.assertRaises(ValueError):contract_log_mass_per_tick(p+1,y)
    def test_position_log_compatibility(self):
        p=logsoftmax(np.random.default_rng(6).normal(size=(6,4)))
        y=[1,1,2]
        v=position_log_compatibility(p,y)
        self.assertEqual(v.shape,(3,))
        np.testing.assert_allclose(v,(position_weights(p,y)*p[:,y]).sum(0))
        self.assertTrue(np.all(v<=0))
        with self.assertRaises(ValueError):position_log_compatibility(p+1,y)
    def test_endpoint_span_enumeration(self):
        p=logsoftmax(np.random.default_rng(92).normal(size=(6,4)))
        bank=EndpointBank({'a':[[1,1],[1,2]],'b':[[2]]},4,4)
        for t,v in enumerate(p):
            z=bank.push(v)
            for key,paths in {'a':[[1,1],[1,2]],'b':[[2]]}.items():
                for age in range(1,len(z[key])+1):
                    q=p[t-age+1:t+1];mass=0.
                    for path in paths:
                        for seq in itertools.product(range(4),repeat=age):
                            if not seq[0] or not seq[-1] or greedy(np.eye(4)[list(seq)])!=path:continue
                            mass+=np.exp(sum(q[i,k] for i,k in enumerate(seq)))/len(paths)
                    self.assertAlmostEqual(np.exp(z[key][age-1]),mass,places=12)
        bank.reset();a=bank.push(p[0]);self.assertEqual(len(a['a']),1)
        self.assertEqual(a['a'][0],-np.inf)
        with self.assertRaises(ValueError):EndpointBank({'a':[[1,1]]},4,2)
    def test_padding_counterexample(self):
        p=np.log([[.2,.6,.2],[.2,.2,.6]])
        tail=np.log(np.tile([.999,.0005,.0005],(8,1)))
        a=contract_log_mass_per_tick(p,[[1,2]])
        b=contract_log_mass_per_tick(np.r_[p,tail],[[1,2]])
        self.assertLess(b*10,a*2)
        self.assertGreater(b,a)
        bank=EndpointBank({'a':[[1,2]],'b':[[2,1]]},3,10)
        bank.push(p[0]);z=bank.push(p[1])
        self.assertAlmostEqual(np.exp(z['a'][1]),.36)
        prior=z['a'].copy()
        for v in tail:bank.push(v)
        np.testing.assert_array_equal(z['a'],prior)
    def test_gap_endpoint_enumeration(self):
        p=logsoftmax(np.random.default_rng(93).normal(size=(6,4)))
        bank=GapEndpointBank({'a':[[1,1],[1,2]],'b':[[2]]},4,4,1)
        for t,v in enumerate(p):
            z=bank.push(v)
            for key,paths in {'a':[[1,1],[1,2]],'b':[[2]]}.items():
                for age in range(1,len(z[key])+1):
                    q=p[t-age+1:t+1];mass=0.
                    for path in paths:
                        for seq in itertools.product(range(4),repeat=age):
                            if not seq[0] or not seq[-1] or any(a==b==0 for a,b in zip(seq,seq[1:])) or greedy(np.eye(4)[list(seq)])!=path:continue
                            mass+=np.exp(sum(q[i,k] for i,k in enumerate(seq)))/len(paths)
                    self.assertAlmostEqual(np.exp(z[key][age-1]),mass,places=12)
        with self.assertRaises(ValueError):GapEndpointBank({'a':[[1,1]]},4,4,0)
        bank.reset();self.assertEqual(bank.tick,0)
    def test_pcm40_stream_parity(self):
        x=np.random.default_rng(33).integers(-32768,32767,size=4741,dtype=np.int16)
        s=PCM40Stream();parts=[];i=0
        for n in (1,399,222,777,1,1234,456,10000):
            parts.append(s.push(x[i:i+n]));i+=n
        parts.append(s.flush())
        np.testing.assert_allclose(np.concatenate(parts),stack_frames(mel80(x)),atol=1e-5,rtol=0)
        with self.assertRaises(ValueError):s.push(np.zeros(400,dtype=np.int16))
    def test_native_stream_chunk_parity(self):
        rng=np.random.default_rng(29);H=5;D=4;C=7
        shapes={'conv.weight':(H,D,3),'conv.bias':(H,),'gru.weight_ih_l0':(3*H,H),'gru.weight_hh_l0':(3*H,H),'gru.bias_ih_l0':(3*H,),'gru.bias_hh_l0':(3*H,),'out.weight':(C,H),'out.bias':(C,)}
        m=NativeNumpy({k:rng.normal(0,.2,s) for k,s in shapes.items()});x=rng.normal(size=(25,D))
        st=NativeNumpyStream(m);parts=[st.push(x[:1]),st.push(x[1:4]),st.push(x[4:4]),st.push(x[4:])]
        np.testing.assert_allclose(np.concatenate(parts),m.forward(x[None])[0][0],atol=1e-12,rtol=0)
    def test_phone_verifier_ridge(self):
        x=np.array([[1.,0],[.9,.1],[-1.,0],[-.9,-.1]]);y=np.array([1,1,2,2])
        r=fit_ridge_phone(x,y,4)
        a,seen=phone_compatibility(x,y,r);self.assertTrue(np.all(a>0));self.assertTrue(seen.all())
        a,seen=phone_compatibility(x,np.array([2,2,1,3]),r)
        self.assertTrue(np.all(a[:3]<0));self.assertFalse(seen[-1]);self.assertEqual(a[-1],0)
    def test_balanced_verifier_fit(self):
        x=np.array([[-3.,0],[-2.,1],[-1.,2],[1.,3],[2.,4],[3.,5]])
        y=np.array([0,0,0,1,1,1]);m=fit_balanced_logistic(x,y)
        self.assertTrue(np.all(np.diff(m[-1])<=1e-12))
        z=logistic_score(x,m);self.assertGreater(z[3:].min(),z[:3].max())
        with self.assertRaises(ValueError):fit_balanced_logistic(x,np.zeros(6))
    def test_direct_phone_query_fit(self):
        x=np.array([[1.,0],[-1.,0]])
        a=query_vector(x,[1,2],np.zeros(2),np.ones(2),3)
        b=query_vector(x,[2,1],np.zeros(2),np.ones(2),3)
        np.testing.assert_allclose(b,query_vector(x,[1,2],np.zeros(2),np.ones(2),3,shuffle=[1,0]))
        z=np.array([a,b,a,b]);w,c=fit_direct_linear(z,[1,0,1,0],steps=80)
        s=direct_score(z,w);self.assertGreater(s[0],s[1]);self.assertLess(c[-1],c[0])
    def test_fixed_span_verifier_features(self):
        p=logsoftmax(np.random.default_rng(25).normal(size=(5,4)))
        h=np.arange(15,dtype=float).reshape(5,3)
        a=query_position_features(p,h,[[1,1],[2,3]],-5.)
        self.assertEqual(a['vec'].shape,(2,3));self.assertEqual(len(a['stat']),8)
        self.assertAlmostEqual(a['stat'][0],-2.5)
        self.assertIsNone(query_position_features(p[:1],h[:1],[[1,1]],-np.inf))
    def test_position_margin_gradient(self):
        x=np.random.default_rng(81).normal(size=(5,4));p=logsoftmax(x)
        a=[1,1];b=[2,3];w=position_weights(p,a);v=position_weights(p,b)
        for tau in (None,.5):
            loss,d=position_margin_loss(p,(a,w),(b,v),tau)
            for idx in np.ndindex(x.shape):
                q=x.copy();r=x.copy();q[idx]+=1e-5;r[idx]-=1e-5
                z=(position_margin_loss(logsoftmax(q),(a,w),(b,v),tau)[0]-position_margin_loss(logsoftmax(r),(a,w),(b,v),tau)[0])/2e-5
                self.assertAlmostEqual(d[idx],z,places=7)
    def test_neighborhood_anchored_exact(self):
        p=logsoftmax(np.random.default_rng(405).normal(size=(6,4)))
        y=[[1,1],[1,2],[2,3]]
        bank=GapEndpointBank({str(i):[a] for i,a in enumerate(y)},4,6,2)
        for row in p:q=bank.push(row)
        z=anchored_masses(p,y,2)
        np.testing.assert_allclose(z,[q[str(i)][5] for i in range(3)],atol=1e-12)
        with self.assertRaises(ValueError):anchored_masses(p,[[1],[1]])
    def test_neighborhood_edit_exclusion(self):
        z=edit_neighbors([1,1],4,allowed=[[1,2],[1]])
        self.assertNotIn((1,2),z['sub']);self.assertNotIn((1,),z['del'])
        self.assertEqual(len(z['ins']),len(set(z['ins'])))
        a=np.zeros((4,4));a[1,2]=.6;a[1,3]=.3
        self.assertEqual(alternatives_from_confusion(a,1,1,[3]),[2,3])
    def test_shared_focal_gradient(self):
        x=np.random.default_rng(408).normal(size=(4,4));w=np.array([.1,.2,.3,.4])
        v,d=shared_focal_margin(logsoftmax(x),w,1,2)
        for idx in np.ndindex(x.shape):
            a=x.copy();b=x.copy();a[idx]+=1e-5;b[idx]-=1e-5
            q=(shared_focal_margin(logsoftmax(a),w,1,2)[0]-shared_focal_margin(logsoftmax(b),w,1,2)[0])/2e-5
            self.assertAlmostEqual(q,d[idx],places=7)
        np.testing.assert_allclose(d.sum(1),0,atol=1e-12)
    def test_joint_two_substitution_counterexample(self):
        m=np.zeros((7,7));m[0,1]=m[-1,6]=1.
        for i,z in enumerate([[9,1,15,8,10],[9,4,6,9,15],[5,15,5,1,11],[2,14,1,6,14],[10,10,2,13,2]],1):
            m[i,[0,2,3,4,5]]=np.array(z)/sum(z)
        p=np.log(np.maximum(m,1e-30));p-=np.logaddexp.reduce(p,axis=1,keepdims=True)
        y=[[1,2,4,6],[1,3,4,6],[1,2,5,6],[1,3,5,6]]
        a=np.exp(anchored_masses(p,y,8))
        np.testing.assert_allclose(a,np.array([751944,512082,550332,1501272])/93657397,atol=1e-14)
        self.assertGreater(a[0],a[1]);self.assertGreater(a[0],a[2]);self.assertGreater(a[3],a[0])
    def test_anchored_joint_gradient(self):
        x=np.random.default_rng(414).normal(size=(6,4));p=logsoftmax(x)
        y=[1,1,2];n=[[1,3,2],[2,3,2]]
        a,g=anchored_loss_gradient(p,y,2)
        self.assertAlmostEqual(a,-anchored_masses(p,[y],2)[0],places=12)
        v,d=joint_foil_margin(p,y,n,2)
        for idx in np.ndindex(x.shape):
            b=x.copy();c=x.copy();b[idx]+=1e-5;c[idx]-=1e-5
            q=(joint_foil_margin(logsoftmax(b),y,n,2)[0]-joint_foil_margin(logsoftmax(c),y,n,2)[0])/2e-5
            self.assertAlmostEqual(d[idx],q,places=7)
        np.testing.assert_allclose(d.sum(1),0,atol=1e-12)
    def test_gru_gradient(self):
        r=np.random.default_rng(2);H=3;D=2;C=4
        shapes={'conv.weight':(H,D,3),'conv.bias':(H,),'gru.weight_ih_l0':(3*H,H),'gru.weight_hh_l0':(3*H,H),'gru.bias_ih_l0':(3*H,),'gru.bias_hh_l0':(3*H,),'out.weight':(C,H),'out.bias':(C,)}
        p={k:r.normal(0,.2,s) for k,s in shapes.items()}
        x=r.normal(size=(2,4,D));m=NativeNumpy(p);lp,cache=m.forward(x)
        y=[[1,1],[2,3]]
        d=np.array([ctc_loss_gradient(l,t)[1] for l,t in zip(lp,y)])
        g=m.backward(d,cache)
        def loss():return sum(ctc_loss_gradient(l,t)[0] for l,t in zip(m.forward(x)[0],y))
        for k,v in m.p.items():
            for idx in np.ndindex(v.shape):
                old=v[idx];v[idx]=old+1e-5;a=loss();v[idx]=old-1e-5;b=loss();v[idx]=old
                self.assertAlmostEqual(g[k][idx],(a-b)/2e-5,places=6)


class TestObserverAgreement(unittest.TestCase):
    def test_matched_quartets(self):
        from observer_agreement import matched_quartets
        a=[dict(id=i,group=['g'],index=i,scores=[int(k==i) for k in range(4)])for i in range(4)]
        b=[dict(r) for r in a]
        self.assertEqual(matched_quartets(a,b)['full4'],1)
        b[1]['scores']=[1,1,0,0]
        b[2]['scores']=[1,0,0,0]
        b[3]['scores']=None
        r=matched_quartets(a,b)
        self.assertEqual((r['full4'],r['both_correct'],r['agree'],r['left_only'],r['comparable']),(0,1,1,3,3))
        with self.assertRaises(ValueError):matched_quartets(a,b[:-1])
        b[2]['group']=['other']
        with self.assertRaises(ValueError):matched_quartets(a,b)

class TestAcousticCues(unittest.TestCase):
    def test_physical_controls(self):
        from acoustic_cues import lpc_formants,voice_cues,center_frames
        rng=np.random.default_rng(19);sr=12000;n=24000
        # Known synthetic resonators driven by noise, no human source.
        z=[]
        for f,b in [(480,70),(1850,100),(2900,150)]:
            p=np.exp(-np.pi*b/sr+2j*np.pi*f/sr);z.extend([p,p.conjugate()])
        c=np.poly(z).real;x=rng.normal(size=n);y=np.zeros(n)
        for i in range(len(c),n):y[i]=x[i]-c[1:]@y[i-len(c)+1:i][::-1]
        roots=lpc_formants(y[12000:],sr,12)
        for f in (480,1850,2900):self.assertTrue(any(abs(v-f)<130 for v,b in roots))
        t=np.arange(600)/sr;p=np.sin(2*np.pi*180*t);q=rng.normal(size=len(t))
        self.assertGreater(voice_cues(p,sr)['periodicity'],voice_cues(q,sr)['periodicity'])
        self.assertGreater(voice_cues(p,sr)['low'],voice_cues(q,sr)['low'])
        self.assertEqual(len(center_frames(y,sr,100,120)),0)
        self.assertEqual(len(center_frames(y,sr,100,700)),3)

    def test_sibilant_landmark(self):
        from acoustic_cues import sibilant_region
        sr=24000;t=np.arange(sr)/sr
        a=.1*np.sin(2*np.pi*190*t)
        rng=np.random.default_rng(90);a[9000:11400]+=rng.normal(0,.25,2400)
        start,end=sibilant_region(a,sr,6000,15000)
        self.assertTrue(8500<start<9800 and 10500<end<12000)
        self.assertIsNone(sibilant_region(np.zeros(sr),sr,6000,15000))

class TestDurationLatent(unittest.TestCase):
    def test_extension_preserves_outer_tokens(self):
        from duration_latent import extend_token_noise
        x=np.arange(24,dtype=np.float32).reshape(1,2,12)
        y=extend_token_noise(x,[3,2,5],1,6,np.full((1,2,4),-1,np.float32))
        np.testing.assert_array_equal(y[...,:3],x[...,:3])
        np.testing.assert_array_equal(y[...,9:14],x[...,5:10])
        np.testing.assert_array_equal(y[...,4:8],-1)
        with self.assertRaises(ValueError):extend_token_noise(x,[3,2,5],1,1,np.empty((1,2,0)))

# Keep the active CI entry point unchanged; collect all appended offline suites.
from test_matched_acoustic_contrast import Test as TestMatchedAcousticContrast
from test_ctc_transition import Tests as TestCtcTransitionContracts
from test_context_intervention import Tests as TestContextInterventionContracts
from test_source_pair_balance import Tests as TestSourcePairBalanceContracts

from test_ctc_sequence_risk import Tests as TestCtcSequenceRiskContracts
from test_representation_alignment import Tests as TestRepresentationAlignmentContracts
from test_onnx_tap_utils import Tests as TestOnnxTapContracts

from test_context_availability import TestContextAvailability

from test_aux_context import TestAuxContext

from test_prefix_refresh import TestPrefixRefresh

from test_delayed_occupancy import DelayTests

from test_ctc_presence import PresenceTests

from test_source_quota import SourceQuotaTests

from test_causal_width import TestCausalWidth

from test_cross_renderer_allocation import TestCrossRendererAllocation


from test_supervised_readout import TestSupervisedReadout

from test_batched_open import TestBatchedOpen

from test_candidate_sequence_distill import TestCandidateSequenceDistill

from test_monotonic_query_match import TestMonotoneQueryMatch

from test_query_match_head import TestQueryMatchHead

from test_monotone_c11 import TestMonotoneC11

from test_exact_window_search import TestExactWindowSearch

from test_acoustic_anchor import TestAcousticAnchor

from test_state_balanced_query import TestStateBalancedQuery

from test_substring_edit import TestSubstringEdit

from test_teacher_clock_contract import TestTeacherClockContract
from test_ctc_endpoint_loss import TestCTCEndpointLoss

from test_gru_history_counterfactual import TestGRUHistoryCounterfactual

from test_hard_window_mining import TestHardWindowMining

from test_window_verifier import TestWindowVerifier

from test_local_relation_distill import TestLocalRelationDistill

from test_phone_state_contrast import TestPhoneState
from test_local_phone_probe import TestLocalPhoneProbe

from test_conditional_state_locator import TestConditionalStateLocator

from test_aligned_event_evidence import TestAlignedEventEvidence

from test_paired_ctc_contrast import TestPairedCTCContrast
from test_full_ctc_state import TestFullCTCState

from test_edit_role_evidence import TestEditRoleEvidence

from test_localized_wave_swap import TestLocalizedWaveSwap

from test_known_interval_insert import TestKnownIntervalInsert

from test_coda_evidence import TestCodaEvidence

from test_coda_evidence_c11 import TestCodaEvidenceC11

from test_speech_batch_intake import TestSpeechBatchIntake

from test_future_suffix_probe import TestFutureSuffixProbe

from test_candidate_grid_fit import TestCandidateGridFit

from test_one_to_one_events import TestOneToOneEvents

from test_event_count_loss import TestEventCountLoss

from test_event_pulse_c11 import TestEventPulseC11

from test_competitive_event_attribution import TestCompetitiveEventAttribution

from test_completion_bag_ranking import TestCompletionBagRanking

from test_causal_query_conditioning import TestCausalQueryConditioning

from test_ordered_segment_graph import TestOrderedSegmentGraph

from test_ordered_segment_emit_c11 import TestOrderedSegmentEmitC11

from test_paired_phone_identity import TestPairedPhoneIdentity

from test_phone_identity_anchor import TestPhoneIdentityAnchor

from test_phone_identity_anchor_c11 import TestPhoneIdentityAnchorC11

from test_render_input_contract import RenderInputContractTests
from test_source_supervision import SourceSupervisionTest

from test_weak_vowel_diagnostic import WeakVowelDiagnosticTest

from test_phonetic_label_diagnostic import PhoneticLabelDiagnosticTest

from test_positional_phone_contract import PositionalPhoneContractTests

from test_explicit_ipa_bridge import ExplicitIpaBridgeTest

from test_grouped_vowel_diagnostic import GroupedVowelDiagnosticTest

from test_local_vowel_probe import LocalVowelProbeTest

from test_causal_local_vowel import CausalLocalVowelTest

from test_causal_local_vowel_c11 import TestCausalLocalVowelC11

from test_excursion_mining import ExcursionMiningTest

from test_ordered_local_confirmation import OrderedLocalConfirmationTest

from test_ctc_position_alignment import CtcPositionAlignmentTest

from test_onset_acoustic_probe import OnsetAcousticProbeTest

from test_recovered_observer_contract import ObserverTests as RecoveredObserverContractTests

from test_tail_spectral_probe import TailSpectralProbeTests

from test_numeric_render_receipt import NumericRenderReceiptTests

from test_tail_locality_candidate import TailLocalityTests
from test_bounded_tail_probe import BoundedTailProbeTests

from test_pronunciation_collision_contract import PronunciationCollisionTests
from test_vowel_local_features import VowelLocalTests
from test_contrast_ctc_diagnostic import ExactCtcTests

from test_local_transition_features import TransitionFeatureTests
from test_neutral_anchor_contract import NeutralAnchorTests

from test_transition_support import TransitionSupportTests

from test_negative_event_sampling import EventSamplingTests
from test_positive_gradient_guard import GradientGuardTests

from test_factorized_event import FactorizedTests
from test_joint_witness import JointWitnessTests
from test_event_presence_ring import EventPresenceRingTests

from test_boundary_residual import BoundaryResidualTests

from test_filler_competition import FillerCompetitionTests

from test_native_timing_receipt import NativeTimingReceiptTests
from test_source_matched_schedule import SourceMatchedScheduleTests

from test_matcha_render import MatchaRenderTests

from test_lexicon_pairs import LexiconPairsTests
from test_paired_continuous import PairedContinuousTests
from test_span_witness import SpanWitnessTests

from test_representation_probe import RepresentationProbeTests
from test_word_embedding_loss import WordEmbeddingLossTests
from test_embedding_ring import EmbeddingRingTests
from test_temporal_pool import TemporalPoolTests

from test_interval_loss import TestContinuousIntervalLoss
from test_context_probe import TestEndpointContextProbe
from test_score_distill import TestCausalIntervalScoreDistill
from test_proposal import TestCausalBlockProposals
from test_proposal_block import TestProposalBlockC11
from test_voice_stress_contract import TestVoiceStressContract
from test_phase_audit import TestPhaseAudit
from test_rank_proposal import TestRankProposal
from test_rank_energy import TestRankEnergyC11
from test_verify_model import TestSmallProposalVerifier
from test_piper_ids import TestNativePiperIds
from test_source_split_contract import TestSourceSplitContract
from test_voice_subspace import TestVoiceSubspace
from test_qualified_view_schedule import TestQualifiedViewSchedule
from test_phone_corpus import TestPhoneCorpus
from test_coarse_ctc import TestCoarseCTC
from test_phone_alignment import TestPhoneAlignment
from test_local_anchor import TestLocalAnchor
from test_causal_clock import TestCausalClock
from test_stack20 import TestStack20C11
from test_native_duration_contrast import NativeDurationContrastTest
from test_phase_local_evidence import PhaseLocalEvidenceTest
from test_edge_acoustic_probe import EdgeAcousticProbeTest
from test_carrier_bracket import CarrierBracketTest
from test_matched_domain_probe import MatchedDomainProbeTest
from test_conditional_phone_score import ConditionalPhoneScoreTest
from test_position_path import PositionPathTest
from test_position_margin_loss import PositionMarginLossTest
from test_deletion_odds import DeletionOddsTest
from test_occurrence_contract import OccurrenceContractTests

from test_context_ctc import ContextCtcTests
from test_native_duration import NativeDurationTests

from test_sequence_attention import SequenceAttentionTests
from test_context_role_mass import ContextRoleMassTests

from test_zipa_frontend import ZipaFrontendTests
from test_ipa_contract import IpaContractTests
from test_ctc_trie_union import CtcTrieUnionTests
from test_ipa_arpabet_lattice import IpaArpabetTests
from test_ctc_occurrence import CtcOccurrenceTests
from test_ctc_occurrence_loss import OccurrenceLossTests
from test_ctc_occurrence_runtime import CtcOccurrenceRuntimeTests

from test_composed_query import ComposedQueryTests
from test_native_occurrence import NativeOccurrenceTests
from test_sequence_coverage import SequenceCoverageTests
from test_ordered_occurrence import OrderedOccurrenceTests

from test_causal_widen import TestCausalWiden
from test_sequence_supervision import TestSequenceSupervision

from test_complete_window_clock import CompleteWindowClockTests
from test_frozen_projection import FrozenProjectionTests
from test_monotone_anchor import MonotoneAnchorTests
from test_window_rms import WindowRmsTests
from test_occurrence_pair_margin import PairMarginTests

from test_window_energy_guard import EnergyGuardTests

from test_guarded_occurrence import GuardedOccurrenceTests
from test_pcm_gain_balance import PcmGainBalanceTests
from test_capped_window_rms import CappedWindowRmsTests

from test_sequence_competition import SequenceCompetitionTests
from test_ctc_substitution_mass import SubstitutionMassTests
from test_mass_verifier import MassVerifierTests

from test_event_scan_contract import EventScanContractTests

from test_ctc_prefix_moments import PrefixMomentTests
from test_ctc_projected_partition import ProjectedPartitionTests

from test_prefix_peak_alignment import PrefixPeakAlignmentTests
from test_spectral_residual import SpectralResidualTests
from test_rowwise_int8 import RowwiseInt8Tests

from test_feature_kd_clock import ClockTests as FeatureKDClockTests

from test_activation_lowrank import ActivationLowrankTests
from test_reduced_rank_regression import ReducedRankRegressionTests
from test_fixed_receptive_tile import FixedReceptiveTileTests

from test_cascade_budget import CascadeBudgetTests
from test_query_gate import QueryGateTests
from test_compute_token_bucket import ComputeTokenBucketTests

from test_visible_window_contract import VisibleWindowContractTests
from test_projected_occurrence_table import ProjectedOccurrenceTableTests
from test_open_panel_competition import OpenPanelCompetitionTests

from test_batched_ctc_literal import BatchedCTCLiteralTests

from test_ctc_zone_occurrence import CTCZoneOccurrenceTests

from test_query_presence import QueryPresenceTests
from test_aligned_acoustic_presence import AlignedAcousticPresenceTests
from test_monotone_query_match import MonotoneQueryMatcherTests
from test_monotone_path_numpy import MonotonePathNumpyTests

from test_ctc_recent_completion import CTCRecentCompletionTests
from test_recent_query_match import RecentQueryMatcherTests
from test_ctc_recent_completion_native import NativeRecentCompletionTests

from test_ctc_recent_torch import RecentTorchTests
from test_ctc_emission_distill import EmissionDistillTests
from test_event_policy import EventPolicyTests

from test_observer_qualification import ObserverQualificationTests

from test_ctc_conditioned_occupancy import ConditionedOccupancyTests
from test_causal_multiscale_emission import CausalMultiscaleTests

from test_native_bypass_contract import NativeBypassTests

if __name__=='__main__':unittest.main()

from test_segment_boundary_supervision import SegmentBoundarySupervisionTest

from test_enrollment_template_dtw import EnrollmentTemplateDtwTest

from test_bounded_segment_decision import BoundedSegmentDecisionTest

from test_causal_interval_dtw import CausalIntervalDtwTest

from test_aligned_audio_metric import AlignedAudioMetricTest

from test_causal_interval_dtw_c11 import CausalIntervalDtwC11Test

from test_aligned_audio_encoder_gradient import AlignedAudioEncoderGradientTest

from test_registered_interval_verifier import RegisteredIntervalVerifierTest

from test_phoneme_block_competition import PhonemeBlockCompetitionTest

from test_ctc_pair_partition import PairPartitionTests

from test_ctc_recent_pair_torch import RecentPairTests
from test_ctc_pair_distillation import PairDistillationTests

from test_cascade_budget import CausalCascadeBudgetTests
from test_cascade_gate_native import CascadeNativeTests

from test_conditional_emission_refiner import ConditionalRefinerTests
from test_candidate_ceiling import CandidateCeilingTests

from test_depth_projection import DepthProjectionTests
from test_depth_linear_probe import DepthLinearProbeTests
from test_onnx_residual_prune import ResidualPruneTests

from test_onnx_residual_mask import ResidualMaskTests
from test_causal_energy_endpoint import EnergyEndpointTests

from test_causal_peak_scheduler import PeakSchedulerTests
from test_causal_peak_c import PeakCTests

from test_query_cohort import QueryCohortTests
from test_query_proposal_features import ProposalFeatureTests
from test_query_proposal_head import ProposalHeadTests

from test_query_path_audit import QueryPathAuditTests
from test_ordinary_quality_gate import OrdinaryQualityGateTests

from test_boundary_receipt import BoundaryReceiptTests
from test_recipe_selection import RecipeSelectionTests

from test_root_pair_summary import RootPairSummaryTests
from test_evidence_weight import EvidenceWeightTests

from test_ctc_path_contrast import CTCPathContrastTests
from test_causal_teacher_tick import CausalTeacherTickTests

from test_free_label_slots import FreeLabelSlotTests

from test_representation_contract import RepresentationContractTests

from test_historical_acceptance_review import HistoricalAcceptanceReviewTests

from test_event_calibration import EventCalibrationTests

from test_event_matched import T as EventMatchedCalibrationTests

from test_endpoint_contract import EndpointContractTests

from test_rank_output_fold import RankOutputFoldTests

from test_local_evidence import LocalEvidenceTests

from test_phonological_map import PhonologicalMapTests
from test_dense_lag_contract import DenseLagTests

from test_direct_feature_contract import DirectFeatureTests

from test_manner_gate import MannerGateTests
