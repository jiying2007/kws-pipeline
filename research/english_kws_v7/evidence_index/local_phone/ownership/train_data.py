"""Same-budget warm continuation with TRAIN-only waveform noise-location augmentation.
Dense vs contiguous sequence vs contiguous sequence + explicit open competition."""
from pathlib import Path
import sys,json,collections,time,math,numpy as np,torch
from torch.nn.functional import log_softmax,softplus
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone'
sys.path[:0]=[str(R/'v1355_segmental'),str(B),str(R/'v1354_noise_location'),str(R/'v1350_query_coverage'),str(R/'v1347_reciprocal')]
from train_local import open_audio,load_encoder,extract,sha,H,Local,PHONES,targets,interval_mask
from mix import mask,split
from render import C
from segment import torch_score
J=lambda p:json.loads(p.read_text())
ARMS=('dense','segment','open')
def ids(q):return tuple(PHONES.index(v.rstrip('012'))for v in q)
def contains(seq,q):return any(tuple(seq[i:i+len(q)])==q for i in range(len(seq)-len(q)+1))
def load_warm():
    _,mu,sd,base=load_encoder('baseline');f=B/'warm_dense-model.pt';a=J(B/'warm_dense-fit.json')
    if sha(f)!=a['sha']or a['base_encoder_sha']!=base or a['manifest_sha']!=sha(B/'manifest.json'):raise ValueError('baseline')
    m=Local(64);m.load_state_dict(torch.load(f,weights_only=True));return m,mu,sd,a['sha']
def geometry(r,n,carrier,others):
    q=ids(r['qs'][r['role']]);foil=ids(r['qs'][1-r['role']]);t=(np.arange(n)+1)*160-640;s,e=r['span'];v=np.flatnonzero((t>=s+r['mark_offset'])&(t<e+r['mark_offset']))
    if len(v)<len(q)or (np.diff(v)!=1).any():raise ValueError('body geometry')
    st=int(v[0]);N=len(v);pre,pp,post,po=C['TRAIN'][carrier];p=ids(pp.replace('|',' ').split());z=ids(po.split());seq=p+q+z
    opts=[x for x in others[len(q)]if x!=q and x!=foil and not contains(seq,x)]
    if not opts:raise ValueError('absent query')
    # Deterministic negative chosen by pair-role hash, independent of model scores.
    neg=opts[(r['pair']*17+r['role']*31)%len(opts)]
    # Background span contains at least 50% known carrier speech, no nominal body within 80ms.
    _,valid=targets(r,n);Y,_=targets(r,n);known=valid&(Y[:,39]<.5)
    best=None
    for a,b,phones in ((0,max(0,st-8),p),(min(n,st+N+8),n,z)):
        if contains(phones,q):continue
        nn=min(N,b-a)
        if nn<2*len(q):continue
        for i in range(a,b-nn+1):
            v0=int(known[i:i+nn].sum())
            if v0<nn*.5:continue
            rank=(v0/nn,nn,-i)
            if best is None or rank>best[0]:best=(rank,i,nn)
    return dict(q=q,foil=foil,negative=neg,start=st,length=N,background=None if best is None else [best[1],best[2]])
def prepare():
    d=J(B/'manifest.json');A=open_audio(d)
    if set(A)!=set(d['sources']):raise ValueError('source archive')
    _,mu,sd,base=load_warm();D=collections.defaultdict(dict);allq=collections.defaultdict(set);F={};T={};G={};receipt=[];mass=np.zeros(40);aug=collections.Counter()
    upstream=J(R/'v1350_query_coverage/manifest.json');carriers={(r['pair'],r['role']):r['carrier']for r in upstream['rows']if r['split']=='TRAIN'and r['condition']=='clean'}
    for r in d['rows']:
        if r['split']!='TRAIN':continue
        if not r['qualified']:raise ValueError('train admission')
        D[r['pair']][r['condition'],r['role']]=r
        for q in r['qs']:allq[len(q)].add(ids(q))
    allq={k:sorted(v)for k,v in allq.items()}
    for p,g in sorted(D.items()):
        rs=[g['clean',i]for i in (0,1)]
        x=[];y=[]
        for i in (0,1):
            for co,z in [('clean',x),('white5',y)]:
                r=g[co,i];a=A[r['pcm_source']][r['pcm_key']]
                if H(a)!=r['pcm_sha']:raise ValueError('PCM')
                z.append(a)
        rng=np.random.default_rng(np.random.SeedSequence([1356,p]));guard=int(rng.choice([0,640,1280]));jitter=int(rng.choice([-320,0,320]));a=min(r['span'][0]+r['mark_offset']for r in rs)+jitter;b=max(r['span'][1]+r['mark_offset']for r in rs)+jitter
        m=mask(len(x[0]),a,b,guard)
        if m is None:m=mask(len(x[0]),a-jitter,b-jitter,0);aug['fallback_guard']+=1
        if m is None:raise ValueError('mask geometry')
        for i,r in enumerate(rs):
            u,v,fa,fb=split(x[i],y[i],m)
            for co,a0,ef in [('clean',x[i],0.),('white5',y[i],1.),('body_noise',u,fa),('context_noise',v,fb)]:
                k=(p,co,i);z=(extract(a0)-mu)/sd;Y,V=targets(r,len(z));F[k]=z;T[k]=(Y,V);mass+=Y.sum(0)
                if co=='clean':G[p,i]=geometry(r,len(z),carriers[r['original_pair'],i],allq)
                receipt.append(dict(pair=p,role=i,root=r['root'],mode=co,pcm_sha=H(a0),feature_sha=H(z),target_sha=H(Y),mask_sha=H(m),guard=guard,jitter=jitter,energy_fraction=ef,valid_frames=int(V.sum()),geometry=G[p,i]))
                aug[co]+=1
    if (mass<=0).any():raise ValueError('class missing')
    w=np.clip(np.sqrt(np.median(mass[:39])/mass),.35,3.).astype(np.float32)
    roots={root:[p for p,r in D.items()if r['clean',0]['root']==root]for root in ('piper','kitten')};rng=np.random.default_rng(1356);orders={k:list(rng.permutation(v))for k,v in roots.items()};used=collections.Counter();schedule=[]
    for step in range(192):
        a=[]
        for i in range(8):
            rt=('piper','kitten')[i%2];p=int(orders[rt][used[rt]%len(orders[rt])]);used[rt]+=1
            co=str(rng.choice(['clean','white5','body_noise','context_noise'],p=[.25,.5,.125,.125]));a.append([p,co])
        schedule.append(a)
    (P/'schedule.json').write_text(json.dumps(schedule,separators=(',',':'))+'\n')
    (P/'feature-receipt.json').write_text(json.dumps(dict(source_manifest=sha(B/'manifest.json'),base=base,mean=mu.tolist(),std=sd.tolist(),class_weights=w.tolist(),feature_rows=receipt,aug=aug,known_background=sum(g['background']is not None for g in G.values())),separators=(',',':'))+'\n')
    print('prepared',len(receipt),'pairs',len(D),'background',sum(g['background']is not None for g in G.values()),dict(aug),flush=True)
    return F,T,G,w,schedule,base
def group_scores(lp,keys,G):
    records=[]
    for i,(p,co,r)in enumerate(keys):
        g=G[p,r];n=g['length'];s=g['start']
        for q in ('q','foil','negative'):records.append((i,s,n,g[q]))
        if g['background']is not None:
            a,b=g['background'];records.append((i,a,b,g['q']))
    N=max(x[2]for x in records);K=max(len(x[3])for x in records)
    idx=np.zeros((len(records),N),np.int64);query=np.zeros((len(records),K),np.int64);nn=[];uu=[];bb=[]
    for i,(j,s,n,q)in enumerate(records):
        idx[i,:n]=np.arange(s,s+n);query[i,:len(q)]=q;nn.append(n);uu.append(len(q));bb.append(j)
    z=lp[torch.tensor(bb)[:,None],torch.tensor(idx)];v=torch_score(z,torch.tensor(query),torch.tensor(nn),torch.tensor(uu))
    pos=[];foil=[];negative=[];bg=[];i=0
    for p,co,r in keys:
        pos.append(v[i]);foil.append(v[i+1]);negative.append(v[i+2]);i+=3
        if G[p,r]['background']is not None:bg.append(v[i]);i+=1
    return torch.stack(pos),torch.stack(foil),torch.stack(negative),torch.stack(bg)if bg else v[:0]
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);F,T,G,w,S,base=prepare();w=torch.tensor(w)
    for arm in ARMS:
        torch.manual_seed(1355);m,mu,sd,b=load_warm()
        if b!=base:raise ValueError('base')
        opt=torch.optim.AdamW(m.parameters(),lr=.0007);start=time.monotonic();stats=collections.Counter();losses=[]
        for step,batch in enumerate(S):
            keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);valid=np.zeros((len(keys),N),bool)
            for j,k in enumerate(keys):
                n=len(F[k]);x[j,:n]=F[k];y[j,:n],valid[j,:n]=T[k]
            lp=log_softmax(m(torch.tensor(x)),dim=-1);V=torch.tensor(valid);Y=torch.tensor(y)*w;ce=-(lp*Y).sum(-1)[V].sum()/Y.sum(-1)[V].sum()
            p,f,n,bg=group_scores(lp,keys,G);seq=-p.mean()
            # Absolute score target .08 for absent sequence, margin .12 log per frame for wrong foil.
            neg=torch.cat([n,bg]);op=(softplus(8*(f-p+.12))/8).mean()+(softplus(8*(neg-math.log(.08)))/8).mean()
            loss=ce+(.5*seq if arm!='dense'else 0)+(.5*op if arm=='open'else 0)
            if not torch.isfinite(loss):raise ValueError('loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
            stats['examples']+=len(keys);stats['valid_frames']+=int(valid.sum());stats['sequence_terms']+=len(p);stats['absent_terms']+=len(n);stats['background_terms']+=len(bg);stats.update(c for _,c,_ in keys)
            losses.append([float(ce.detach()),float(seq.detach()),float(op.detach()),float(p.detach().mean()),float(f.detach().mean()),float(neg.detach().mean())])
            if (step+1)%96==0:print(arm,step+1,np.mean(losses[-32:],0).tolist(),round(time.monotonic()-start,1),flush=True)
        fp=P/(arm+'-model.pt');torch.save(m.state_dict(),fp)
        (P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(fp),base=base,params=sum(x.numel()for x in m.parameters()),updates=len(S),counts=stats,last32=np.mean(losses[-32:],0).tolist(),schedule_sha=sha(P/'schedule.json'),feature_sha=sha(P/'feature-receipt.json'),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
