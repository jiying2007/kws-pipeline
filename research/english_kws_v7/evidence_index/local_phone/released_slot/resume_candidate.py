from pathlib import Path
import ast,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax,softplus,binary_cross_entropy_with_logits
from train_margin import prepare,load_init,J,sha,H,extract,contains
from outer import scan
from proposal import choose,near_mask
from candidate import cube,Identity,Reject,rejection_features
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment'
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];m,mu,sd,_=load_init();m.eval();F0,T,G,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz')
    eligible=[i for i,c in enumerate(C)if c['split']!='head_fit' and len(c['jitter']['0'])==len(c['q']) and min(c['jitter']['0'])>=0]
    lp={};t=time.monotonic();parity=0
    with torch.no_grad():
        for i in eligible:
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];lp[i]=log_softmax(z,-1).numpy()
    f=P/'identity-model.pt';f2=P/'rejection-model.pt';w=torch.load(f,weights_only=True);w2=torch.load(f2,weights_only=True);model=Identity();model.load_state_dict(w['model']);model.eval();mu0=w['mu'];sd0=w['sd'];reject=Reject();reject.load_state_dict(w2['model']);reject.eval();rmu=w2['mu'];rsd=w2['sd']
    def score(logp,s,d,qs):
        f,m=cube(logp,s,d,qs);x=torch.tensor(f);mask=torch.tensor(m);b=(x[...,0]*mask).sum(-1)/mask.sum(-1);id,z=model(x,mask,mu0,sd0);r=reject((rejection_features(x,mask,z)-rmu)/rsd);return np.stack([b.numpy(),id.numpy(),r.numpy()])
    out=[];ag=collections.defaultdict(list);evalcells=0
    with torch.no_grad():
        for i,logp in lp.items():
            c=C[i];k=len(c['q']);qs=[c['q'],c['foil']]+c['absent'];Ls=[k*j for j in (4,6,8,10)];v,s,d=scan(logp,qs,Ls)
            ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];near=near_mask(s,d,lo,hi);j=c['unrelated'];neg=None
            if j is not None:
                V,S,E=scan(lp[j],[c['q']],Ls)
            for phase in (0,2):
                sel=choose(s,d,None,phase);a=score(logp,s[sel],d[sel],qs);n=near[sel];err=float(np.max(np.abs(a[0]-v[sel])));parity=max(parity,err);assert err<1e-5
                evalcells+=a[0].size
                if j is not None:
                    zz=choose(S,E,None,phase);neg=score(lp[j],S[zz],E[zz],[c['q']]).max((1,2));evalcells+=len(zz)
                for mi,mode in enumerate(('baseline','identity','reject')):
                    z=a[mi];p=int(z[:,0].argmax());joint=bool(n[p]and z[p,0]>z[:,1:].max());b=None
                    if n.any():b=int(np.flatnonzero(n)[np.argmax(z[n,0])])
                    rec=dict(i=i,phase=phase,mode=mode,coverage=bool(n.any()),near_peak=bool(n[p]),joint=joint,sibling_win=bool(b is not None and z[b,0]>z[b,1]),all_same=bool(b is not None and z[b,0]>z[b,1:].max()),best=float(z[p,0]),near=float(z[b,0])if b is not None else None,off=float(z[~n,0].max())if (~n).any()else None,wrong=float(z[:,1:].max()),negative=float(neg[mi])if neg is not None else None,windows=len(sel),frames=len(logp))
                    out.append(rec);ag[c['split'],c['source'],c['condition'],phase,mode].append(rec)
    result={}
    for key,rr in ag.items():
        u=[r for r in rr if r['negative'] is not None];p=np.array([r['best']for r in u]);n=np.array([r['negative']for r in u]);d=p[:,None]-n[None,:];rec=dict(n=len(rr),coverage=sum(r['coverage']for r in rr),near_peak=sum(r['near_peak']for r in rr),joint=sum(r['joint']for r in rr),sibling_win=sum(r['sibling_win']for r in rr),all_same=sum(r['all_same']for r in rr),unrelated_n=len(u),unrelated_win=int((p>n).sum()),unrelated_auc=float(np.mean((d>0)+.5*(d==0))),positive_ge0=sum(r['near'] is not None and r['near']>=0 for r in rr),wrong_ge0=sum(r['wrong']>=0 for r in rr),off_ge0=sum(r['off'] is not None and r['off']>=0 for r in rr),unrelated_ge0=int((n>=0).sum()))
        result['|'.join(map(str,key))]=rec
    train=J(P/'candidate-train-receipt.json');sched=J(P/'candidate-schedule.json');counts=train['counts'];assert len(sched['identity'])==len(sched['reject'])==256
    meta=dict(scope='TRAIN head-fit actual releases; evaluation resumed from completed weights after strict float32 tolerance failed; no training rerun; no continuous FAR',base=D['base'],forwards=len(eligible),train_clips=len(train['rows']),eval_clips=len(lp),train_samples=sum(v for k,v in counts.items()if k!='no_near'),identity_pairs=counts['sibling_same']+counts['absent_same'],counts=counts,eval_cells=int(evalcells),baseline_max_float32_error=parity,identity_params=sum(p.numel()for p in model.parameters()),rejection_params=sum(p.numel()for p in reject.parameters()),identity_sha=sha(f),rejection_sha=sha(f2),identity_updates=len(sched['identity']),rejection_updates=len(sched['reject']),identity_draws=sum(map(len,sched['identity'])),rejection_draws=sum(map(len,sched['reject'])),final_training_loss='not persisted before initial evaluation assertion; not reconstructed',schedule_sha=sha(P/'candidate-schedule.json'),train_receipt_sha=sha(P/'candidate-train-receipt.json'),seconds=time.monotonic()-t,groups=result)
    (P/'candidate-aggregate.json').write_text(json.dumps(meta,indent=2)+'\n');(P/'private-candidate.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print({k:v for k,v in meta.items()if k!='groups'},flush=True)
    for k,v in result.items():
        if 'exposed_check' in k and 'white5' in k:print(k,v,flush=True)
if __name__=='__main__':main()
