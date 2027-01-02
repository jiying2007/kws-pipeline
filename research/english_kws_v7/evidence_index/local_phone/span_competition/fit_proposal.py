from pathlib import Path
import ast,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import prepare,load_init,J,sha,H,extract
from outer import scan
from proposal import features,heuristic,choose,near_mask
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment'
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);rng=np.random.default_rng(1369);torch.manual_seed(1369)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];m,mu,sd,_=load_init();m.eval();F0,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz')
    eligible=[i for i,c in enumerate(C)if len(c['jitter']['0'])==len(c['q']) and min(c['jitter']['0'])>=0]
    lp={};t=time.monotonic();X=[];Y=[];groups=collections.defaultdict(list);counts=collections.Counter();receipt=[]
    with torch.no_grad():
        for i in eligible:
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];logp=log_softmax(z,-1).numpy()
            if c['split']!='head_fit':lp[i]=logp;continue
            k=len(c['q']);q=[c['q']];v,s,d=scan(logp,q,[k*j for j in (4,6,8,10)]);f=features(logp,s,d,k);ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];near=near_mask(s,d,lo,hi)
            # choose without using query scores; positive and negative geometries only
            pos=np.flatnonzero(near);neg=np.flatnonzero(~near)
            if not len(pos) or not len(neg):counts['skip']+=1;continue
            pp=rng.choice(pos,16,replace=len(pos)<16);nn=rng.choice(neg,16,replace=len(neg)<16);hard=neg[np.argsort(heuristic(f)[neg])[-min(16,len(neg)):]]
            if len(hard)<16:hard=rng.choice(hard,16,replace=True)
            sel=np.r_[pp,nn,hard];start=len(X);X.extend(f[sel]);Y.extend(near[sel].astype(np.float32));groups[c['source'],c['condition']].extend(range(start,start+len(sel)));counts[c['source']+'|'+c['condition']]+=1
            receipt.append(dict(i=i,selected=sel.tolist(),positive=int(near[sel].sum())))
    # balanced sampling: 32 per root/condition in each update, identical rule for all.
    X=np.asarray(X,np.float32);Y=np.asarray(Y,np.float32);n0=X.shape[1];mean=X.mean(0);sd0=X.std(0).clip(.03,None);X=(X-mean)/sd0
    model=torch.nn.Sequential(torch.nn.Linear(n0,24),torch.nn.ReLU(),torch.nn.Linear(24,1));opt=torch.optim.AdamW(model.parameters(),lr=.001);losses=[];schedule=[]
    assert len(groups)==4
    for it in range(256):
        ix=np.concatenate([rng.choice(v,32,replace=False)for _,v in sorted(groups.items())]);schedule.append(ix.tolist())
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(torch.tensor(X[ix])).squeeze(1),torch.tensor(Y[ix]));opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    f=P/'proposal-model.pt';torch.save(dict(model=model.state_dict(),mu=torch.tensor(mean),sd=torch.tensor(sd0)),f);model.eval()
    (P/'proposal-schedule.json').write_text(json.dumps(schedule,separators=(',',':'))+'\n')
    (P/'proposal-train-receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
    # All proposal arms release exactly one duration per same end; no future or query-specific score in proposals.
    out=[];agg=collections.defaultdict(list);cells=0
    with torch.no_grad():
        for i,logp in lp.items():
            c=C[i];k=len(c['q']);qs=[c['q'],c['foil']]+c['absent'];Ls=[k*j for j in (4,6,8,10)]
            v,s,d=scan(logp,qs,Ls);cells+=v.size;F=features(logp,s,d,k);r=model(torch.tensor((F-mean)/sd0)).squeeze(1).numpy();h=heuristic(F)
            ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];near=near_mask(s,d,lo,hi);j=c['unrelated']
            V=None
            if j is not None and min(Ls)<=len(lp[j]):
                V,S,E=scan(lp[j],[c['q']],Ls);cells+=V.size;FF=features(lp[j],S,E,k);RH=model(torch.tensor((FF-mean)/sd0)).squeeze(1).numpy();HH=heuristic(FF)
            for phase in (0,2):
                prev=None
                for mode,rank in [('uniform',None),('heuristic',h),('learned',r)]:
                    seen=choose(s,d,rank,phase);assert len(seen)>0
                    if prev is None:prev=(s+d)[seen]
                    else:np.testing.assert_array_equal(prev,(s+d)[seen])
                    z=v[seen];n=near[seen];best=int(z[:,0].argmax());win=z[best,0]>z[:,1:].max()
                    near_score=float(z[n,0].max())if n.any()else None
                    # evaluate target vs competitors on the exact selected best near span
                    same_win=False;global_near_win=False
                    if n.any():
                        b=np.flatnonzero(n)[np.argmax(z[n,0])];same_win=bool(z[b,0]>z[b,1:].max());global_near_win=bool(z[b,0]>z[:,1:].max())
                    neg=None
                    if V is not None:
                        zz=choose(S,E,{'uniform':None,'heuristic':HH,'learned':RH}[mode],phase);neg=float(V[zz,0].max())
                    rec=dict(i=i,mode=mode,phase=phase,windows=len(seen),frames=len(logp),cells=int(z.size),coverage=bool(n.any()),near_peak=bool(n[best]),joint=bool(n[best]and win),same_win=same_win,global_near_win=global_near_win,score=float(z[best,0]),neg=neg,near_score=near_score)
                    out.append(rec);agg[c['split'],c['source'],c['condition'],phase,mode].append(rec)
    results={}
    for g,rr in agg.items():
        u=[r for r in rr if r['neg'] is not None];a=np.array([r['score']for r in u]);b=np.array([r['neg']for r in u]);x=a[:,None]-b[None,:]
        results['|'.join(map(str,g))]=dict(n=len(rr),coverage=sum(r['coverage']for r in rr),near_peak=sum(r['near_peak']for r in rr),joint=sum(r['joint']for r in rr),same_win=sum(r['same_win']for r in rr),global_near_win=sum(r['global_near_win']for r in rr),unrelated_n=len(u),unrelated_win=int((a>b).sum()),unrelated_auc=float(np.mean((x>0)+.5*(x==0))),releases=sum(r['windows']for r in rr),score_cells=sum(r['cells']for r in rr),audio_seconds=sum(r['frames']for r in rr)*.01,releases_per_audio_second=sum(r['windows']for r in rr)/(sum(r['frames']for r in rr)*.01))
    meta=dict(scope='TRAIN head-fit only proposal learning, exposed CHECK and inner-held diagnostics; known query slot count, same 5-frame release cadence, no future, utterance maxima, no continuous FAR',base=D['base'],forward_count=len(eligible),eval_count=len(lp),train_count=dict(counts),train_rows=len(X),parameters=sum(x.numel()for x in model.parameters()),updates=256,draws=256*128,loss_last32=float(np.mean(losses[-32:])),candidate_sha=sha(f),train_receipt_sha=sha(P/'proposal-train-receipt.json'),schedule_sha=sha(P/'proposal-schedule.json'),offline_scan_cells=int(cells),seconds=time.monotonic()-t,groups=results)
    (P/'private-proposals.json').write_text(json.dumps(out,separators=(',',':'))+'\n');(P/'proposal-aggregate.json').write_text(json.dumps(meta,indent=2)+'\n')
    for g,a in results.items():
        if 'exposed_check' in g and 'white5' in g:print(g,a,flush=True)
    print({k:v for k,v in meta.items()if k!='groups'},flush=True)
if __name__=='__main__':main()
