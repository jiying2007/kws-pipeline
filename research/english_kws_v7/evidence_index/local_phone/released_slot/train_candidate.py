from pathlib import Path
import ast,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax,softplus,binary_cross_entropy_with_logits
from train_margin import prepare,load_init,J,sha,H,extract,contains
from outer import scan
from proposal import choose,near_mask
from candidate import cube,Identity,Reject,rejection_features
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment'
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);rng=np.random.default_rng(1370);torch.manual_seed(1370)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];m,mu,sd,_=load_init();m.eval();F0,T,G,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz')
    eligible=[i for i,c in enumerate(C)if len(c['jitter']['0'])==len(c['q']) and min(c['jitter']['0'])>=0]
    lp={};t=time.monotonic();X=[];Masks=[];Y=[];pairs=[];groups=collections.defaultdict(list);pg=collections.defaultdict(list);counts=collections.Counter();receipt=[];cells=0
    def add(z,s,d,q,label,group,kind):
        f,v=cube(z,np.array([s]),np.array([d]),[q]);ix=len(X);X.append(f[0,0]);Masks.append(v[0,0]);Y.append(label);groups[group].append(ix);counts[kind]+=1;return ix
    with torch.no_grad():
        for i in eligible:
            c=C[i];group=(c['source'],c['condition'])
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];logp=log_softmax(z,-1).numpy()
            if c['split']!='head_fit':lp[i]=logp;continue
            key=ast.literal_eval(c['key']);g=G[key[0],key[2]];q=c['q'];k=len(q);fo=c['foil'];bank=[list(w)for w in g['absent']];assert len(bank)>0 and all(not contains(tuple(c['full']),tuple(w))for w in bank)
            qs=[q,fo]+bank;v,s,d=scan(logp,qs,[k*j for j in (4,6,8,10)]);cells+=v.size;ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];near=near_mask(s,d,lo,hi)
            # Never label an incomplete intended word as absent. Clear-carrier off windows require guard and lexical absence.
            off=((s+d<=lo-8)&g['pre_clear'])|((s>=hi+8)&g['post_clear'])
            rr=[]
            for phase in (0,2):
                release=choose(s,d,None,phase);nn=release[near[release]];oo=release[off[release]]
                if not len(nn):counts['no_near']+=1;continue
                best=nn[np.argmax(v[nn,0])];rand=rng.choice(nn);pos=sorted(set([int(best),int(rand)]))
                for j in pos:
                    a=add(logp,s[j],d[j],q,1,group,'positive_near')
                    # same actual span; true lexical sibling is absent from nominal full sentence
                    if g['foil_clear']:
                        b=add(logp,s[j],d[j],fo,0,group,'sibling_same');pg[group].append(len(pairs));pairs.append([a,b])
                    c0=2+int(np.argmax(v[j,2:]));b=add(logp,s[j],d[j],qs[c0],0,group,'absent_same');pg[group].append(len(pairs));pairs.append([a,b])
                    j0,c1=np.unravel_index(np.argmax(v[release,2:]),(len(release),len(bank)));o=release[j0];b=add(logp,s[o],d[o],qs[2+c1],0,group,'absent_any_peak')
                    if len(oo):
                        o=oo[np.argmax(v[oo,0])];b=add(logp,s[o],d[o],q,0,group,'target_clear_off')
                    rr.append([phase,int(j),int(c0),int(o)])
            receipt.append(dict(i=i,rows=rr))
        # Explicit digital background, separate random generator / waveforms. Same released spans & ordinary TRAIN queries.
        bank=sorted({tuple(c['q'])for c in C if c['split']=='head_fit'});bg=[]
        for bi,(rms,kind) in enumerate([(0.,'silence'),(.03,'white003'),(.10,'white010')]):
            pcm=np.clip(np.rint(np.random.default_rng(137000+bi).normal(size=16000*12)*rms*32768),-32768,32767).astype(np.int16);z=m.trunk(torch.tensor((extract(pcm)-mu)/sd)[None],return_hidden=True)[0][0];logp=log_softmax(z,-1).numpy()
            for q in bank:
                k=len(q);v,s,d=scan(logp,[q],[k*j for j in (4,6,8,10)]);sel=choose(s,d,None,0);j=sel[np.argmax(v[sel,0])];a=add(logp,s[j],d[j],q,0,('background',kind),'digital_'+kind)
            bg.append(dict(kind=kind,sha=H(pcm),queries=len(bank)))
    X=np.array(X,np.float32);Msk=np.array(Masks,bool);Y=np.array(Y,np.float32);px=np.array(pairs,int);mu0=torch.tensor(X[Msk].mean(0));sd0=torch.tensor(X[Msk].std(0).clip(.05,None));x=torch.tensor(X);mask=torch.tensor(Msk)
    model=Identity();opt=torch.optim.AdamW(model.parameters(),lr=.002);losses=[];schedule=[]
    for step in range(256):
        sel=np.concatenate([rng.choice(v,32,replace=False)for _,v in sorted(pg.items())]);ij=px[sel];a,b=ij[:,0],ij[:,1]
        v,_=model(x[ij],mask[ij],mu0,sd0);loss=softplus(1-v[:,0]+v[:,1]).mean();opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()));schedule.append(sel.tolist())
    f=P/'identity-model.pt';torch.save(dict(model=model.state_dict(),mu=mu0,sd=sd0),f);model.eval()
    with torch.no_grad():
        _,z=model(x,mask,mu0,sd0);rf=rejection_features(x,mask,z);rmu=rf.mean(0);rsd=rf.std(0).clip(.05,None);rf=(rf-rmu)/rsd
    reject=Reject();opt=torch.optim.AdamW(reject.parameters(),lr=.002);rloss=[];rsched=[]
    grp={k:np.array(v)for k,v in groups.items()};pos={k:v[Y[v]>0]for k,v in grp.items()if k[0]!='background'};neg={k:v[Y[v]==0]for k,v in grp.items()if k[0]!='background'};bgg=np.concatenate([v for k,v in grp.items()if k[0]=='background'])
    for step in range(256):
        aa=np.concatenate([rng.choice(v,16,replace=False)for _,v in sorted(pos.items())]);bb=np.concatenate([rng.choice(v,16,replace=False)for _,v in sorted(neg.items())]+[rng.choice(bgg,16,replace=False)]);sel=np.r_[aa,bb]
        score=reject(rf[sel]);loss=(softplus(-score[:len(aa)]).mean()+softplus(score[len(aa):]).mean())/2;opt.zero_grad();loss.backward();opt.step();rloss.append(float(loss.detach()));rsched.append(sel.tolist())
    f2=P/'rejection-model.pt';torch.save(dict(model=reject.state_dict(),mu=rmu,sd=rsd),f2);reject.eval()
    (P/'candidate-train-receipt.json').write_text(json.dumps(dict(rows=receipt,counts=counts,bg=bg),separators=(',',':'))+'\n')
    (P/'candidate-schedule.json').write_text(json.dumps(dict(identity=schedule,reject=rsched),separators=(',',':'))+'\n')
    (P/'fit-summary.json').write_text(json.dumps(dict(train_samples=len(X),identity_pairs=len(px),counts=dict(counts),train_scan_cells=int(cells),identity_loss_last32=float(np.mean(losses[-32:])),rejection_loss_last32=float(np.mean(rloss[-32:])),identity_updates=len(schedule),rejection_updates=len(rsched)),indent=2)+'\n')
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
                sel=choose(s,d,None,phase);a=score(logp,s[sel],d[sel],qs);n=near[sel];assert np.max(np.abs(a[0]-v[sel]))<1e-5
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
    meta=dict(scope='TRAIN head-fit only actual uniform releases, all nominal absent same-length hard bank, two-phase exposed development; no continuous FAR',base=D['base'],forwards=len(eligible)+3,train_clips=len(eligible)-len(lp),eval_clips=len(lp),train_samples=len(X),identity_pairs=len(px),counts=dict(counts),train_scan_cells=int(cells),eval_cells=int(evalcells),identity_params=sum(p.numel()for p in model.parameters()),rejection_params=sum(p.numel()for p in reject.parameters()),identity_sha=sha(f),rejection_sha=sha(f2),identity_updates=256,rejection_updates=256,identity_loss_last32=float(np.mean(losses[-32:])),rejection_loss_last32=float(np.mean(rloss[-32:])),schedule_sha=sha(P/'candidate-schedule.json'),train_receipt_sha=sha(P/'candidate-train-receipt.json'),seconds=time.monotonic()-t,groups=result)
    (P/'candidate-aggregate.json').write_text(json.dumps(meta,indent=2)+'\n');(P/'private-candidate.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    print({k:v for k,v in meta.items()if k!='groups'},flush=True)
    for k,v in result.items():
        if 'exposed_check' in k and 'white5' in k:print(k,v,flush=True)
if __name__=='__main__':main()
