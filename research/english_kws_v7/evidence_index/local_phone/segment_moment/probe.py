"""Frozen encoder, real synthetic physical intervals, held word-family probe.
No fitting on CHECK, no decoder threshold, no acoustic product claim.
"""
from pathlib import Path
import sys,json,collections,hashlib,time,ast,numpy as np,torch
from torch.nn import functional as F
from train_margin import prepare,load_init,J,sha,H,targets,extract,ids,contains,INIT
from segment_features import MODES,prefix,feature,Head
P=Path(__file__).resolve().parent;R=P.parent
JIT=(0,-1,1)
TEACHER='8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b'
def split_families(G):
    # Any shared normalized word path connects its families; no path leaks
    # between the new head's fit and held subset.
    nodes=sorted({g['q']for g in G.values()});parent={q:q for q in nodes}
    def find(q):
        while parent[q]!=q:parent[q]=parent[parent[q]];q=parent[q]
        return q
    for g in G.values():
        a,b=find(g['q']),find(g['foil'])
        if a!=b:parent[max(a,b)]=min(a,b)
    cc=collections.defaultdict(list)
    for q in nodes:cc[find(q)].append(q)
    ordered=sorted(cc.values(),key=lambda x:hashlib.sha256(repr((1367,x)).encode()).hexdigest())
    held={q for x in ordered[:max(1,len(ordered)//5)]for q in x};fit=set(nodes)-held
    assert all((g['q']in held)==(g['foil']in held)for g in G.values())
    return fit,held,len(ordered)
def native_plans(r,n):
    Y,W=targets(r,n);centers=(np.arange(n)+1)*160-640;q=ids(r['qs'][r['role']]);foil=ids(r['qs'][1-r['role']]);plans=[]
    if not r['qualified'] or len(r['body_marks'])!=len(q):return []
    for j,(a,b,p)in enumerate(r['body_marks']):
        if int(p)!=q[j]:return []
        v=(centers>=a+r['mark_offset'])&(centers<b+r['mark_offset'])&W&(Y[:,p]>=.65)
        plans.append((v,int(p),foil[j],j==r['critical']))
    return plans
def interval(mask,jit,n):
    ix=np.flatnonzero(mask)
    if not len(ix)or (np.diff(ix)!=1).any():return None
    a,b=int(ix[0])+jit,int(ix[-1])+1+jit
    return (a,b)if 0<=a<b<=n else None
def build():
    model,mu,sd,_=load_init();model.eval()
    F0,T,G,M,_,_=prepare();fr=J(P/'feature-receipt.json');roots={ast.literal_eval(r['key']):r['root']for r in fr['rows']}
    fit,held,ncc=split_families(G);pairs={p:('inner_held'if G[p,0]['q']in held else 'head_fit')for p,i in G}
    rows=[];X={m:[]for m in MODES};base=[];slots=[];clip=[]
    with torch.no_grad():
        def add(key,source,co,role,pair,split,q,foil,plans,full,feature_input,pcm_sha,absent):
            z,h=model.trunk(torch.tensor(feature_input)[None],return_hidden=True);h=h[0].numpy();lp=F.log_softmax(z[0],-1).numpy();pp=prefix(h)
            d=dict(key=str(key),pair=str(pair),source=source,condition=co,role=role,split=split,q=list(q),foil=list(foil),full=list(full),pcm_sha=pcm_sha,absent=[list(v)for v in absent],jitter={})
            for j in JIT:
                ix=[]
                for s,(v,y,f,c)in enumerate(plans):
                    ab=interval(v,j,len(h))
                    if ab is None:ix.append(-1);continue
                    a,b=ab;idx=len(rows);ix.append(idx)
                    rows.append(dict(clip=len(clip),slot=s,jitter=j,label=y,foil=f,critical=bool(c),start=a,end=b))
                    for m in MODES:X[m].append(feature(h,pp,a,b,m))
                    base.append(lp[a:b,:39].mean(0))
                d['jitter'][str(j)]=ix
            clip.append(d)
        ph={r['key']:r['pcm_sha']for r in fr['rows']}
        rng=np.random.default_rng(1367)
        for k in sorted(F0):
            p,co,i=k;g=G[p,i];bank=sorted(g['absent']);pick=rng.choice(len(bank),min(8,len(bank)),replace=False)
            add(k,roots[k],co,i,p,pairs[p],g['q'],g['foil'],M[k],g['full'],F0[k],ph[str(k)],[bank[z]for z in pick])
        D=R/'v1366_normalized/check';d=J(D/'check-manifest.json');f=D/'check-audio.npz';assert sha(f)==d['audio_sha'];A=np.load(f)
        allq=sorted({ids(q)for r in d['rows']for q in r['qs']})
        carriers=[('N EY1 M','AH0 G EH1 N'),('S P EH1 L','P L EY1 N L IY0')]
        for r in d['rows']:
            y=A[r['pcm_key']];assert H(y)==r['pcm_sha'];x=(extract(y)-mu)/sd;q=ids(r['qs'][r['role']]);foil=ids(r['qs'][1-r['role']]);a,b=carriers[r['carrier']];full=ids(a.split())+q+ids(b.split());assert q not in fit|held
            bank=[v for v in allq if len(v)==len(q) and v not in (q,foil) and not contains(full,v)]
            add(r['pcm_key'],r['root'],r['condition'],r['role'],('check',r['pair']),'exposed_check',q,foil,native_plans(r,len(x)),full,x,r['pcm_sha'],bank[:8])
    # Actual unrelated ordinary speech: different family, same number of physical
    # body slots, same source/condition and confirmed absent nominal query path.
    groups=collections.defaultdict(list)
    for i,c in enumerate(clip):groups[c['split'],c['source'],c['condition'],len(c['q'])].append(i)
    for i,c in enumerate(clip):
        if c['split']=='head_fit':continue
        candidates=[j for j in groups[c['split'],c['source'],c['condition'],len(c['q'])]if clip[j]['q']not in (c['q'],c['foil']) and not contains(tuple(clip[j]['full']),tuple(c['q'])) and all(t>=0 for t in clip[j]['jitter']['0'])and len(clip[j]['jitter']['0'])==len(c['q'])]
        if all(t>=0 for t in c['jitter']['0'])and len(c['jitter']['0'])==len(c['q'])and candidates:
            # Choose closest total supported physical duration, not acoustic score.
            n=sum(rows[t]['end']-rows[t]['start']for t in c['jitter']['0'])
            def rank(j):return (abs(n-sum(rows[t]['end']-rows[t]['start']for t in clip[j]['jitter']['0'])),hashlib.sha256((str(i)+'|'+str(j)).encode()).hexdigest())
            c['unrelated']=min(candidates,key=rank)
        else:c['unrelated']=None
    out={m:np.asarray(v,np.float32)for m,v in X.items()};out['trunk']=np.asarray(base,np.float32);np.savez_compressed(P/'segment-cache.npz',**out)
    stats=collections.Counter((c['split'],c['source'],c['condition'])for c in clip)
    detail=dict(scope='head-only split: frozen trunk exposed to all historical TRAIN; external V1366 CHECK also exposed as evaluation, not virgin product',base=TEACHER,fit_paths=len(fit),held_paths=len(held),components=ncc,rows=rows,clips=clip,counts={str(k):v for k,v in stats.items()},cache_sha=sha(P/'segment-cache.npz'))
    (P/'segment-receipt.json').write_text(json.dumps(detail,separators=(',',':'))+'\n')
    print('cache',len(rows),len(clip),'split',len(fit),len(held),ncc,stats,flush=True)
def train():
    d=J(P/'segment-receipt.json');fp=P/'segment-cache.npz';assert sha(fp)==d['cache_sha'];Z=np.load(fp);rows=d['rows'];C=d['clips'];Y=np.array([r['label']for r in rows]);G=collections.defaultdict(list)
    for i,r in enumerate(rows):
        x=C[r['clip']]
        if x['split']=='head_fit':G[x['source'],x['condition']].append(i)
    rng=np.random.default_rng(1367);S=[]
    for step in range(192):
        ids0=np.concatenate([rng.choice(v,32,replace=False)for k,v in sorted(G.items())]);S.append(ids0.tolist())
    assert len(G)==4
    (P/'head-schedule.json').write_text(json.dumps(S,separators=(',',':'))+'\n')
    S=np.array(S);counts=np.bincount(Y[S].ravel(),minlength=39);w=np.clip(np.sqrt(np.median(counts[counts>0])/np.maximum(1,counts)),.4,3).astype(np.float32)
    init=None
    for mode in MODES:
        X=Z[mode];torch.manual_seed(1367);m=Head();sig=H(np.concatenate([v.detach().numpy().ravel()for v in m.state_dict().values()]));init=init or sig;assert sig==init
        # Matched per-feature block normalization on actually sampled FIT only.
        V=X[S.ravel()];mu=V.mean(0);sd=V.std(0).clip(.05,None);X=(X-mu)/sd;opt=torch.optim.AdamW(m.parameters(),lr=.001);losses=[];t=time.monotonic()
        for j,ix in enumerate(S):
            a=m(torch.tensor(X[ix]));loss=F.cross_entropy(a,torch.tensor(Y[ix]),weight=torch.tensor(w));opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        f=P/(mode+'-head.pt');torch.save(dict(model=m.state_dict(),mean=torch.tensor(mu),std=torch.tensor(sd)),f)
        m.eval()
        with torch.no_grad():pred=np.concatenate([F.log_softmax(m(torch.tensor(X[i:i+2048])),-1).numpy()for i in range(0,len(X),2048)])
        np.save(P/(mode+'-pred.npy'),pred)
        (P/(mode+'-fit.json')).write_text(json.dumps(dict(mode=mode,base=TEACHER,sha=sha(f),pred_sha=sha(P/(mode+'-pred.npy')),init=init,params=sum(p.numel()for p in m.parameters()),updates=192,examples=int(S.size),schedule_sha=sha(P/'head-schedule.json'),cache_sha=d['cache_sha'],last24=float(np.mean(losses[-24:])),class_counts=counts.tolist(),seconds=time.monotonic()-t),indent=2)+'\n')
        print(mode,'last24',np.mean(losses[-24:]),'seconds',time.monotonic()-t,flush=True)
def auc(a,b):
    a=np.array(a);b=np.array(b);v=a[:,None]-b[None,:];return float(((v>0)+.5*(v==0)).mean())if len(a)and len(b)else None
def summary(a):
    a=np.array(a,float);return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)))if len(a)else dict(n=0)
def evaluate():
    d=J(P/'segment-receipt.json');R0=d['rows'];C=d['clips'];outputs={}
    for mode in ('trunk',)+MODES:
        if mode=='trunk':pred=np.load(P/'segment-cache.npz')['trunk']
        else:
            f=J(P/(mode+'-fit.json'));assert sha(P/(mode+'-pred.npy'))==f['pred_sha'];pred=np.load(P/(mode+'-pred.npy'))
        agg=collections.defaultdict(lambda:collections.defaultdict(list));pairs=collections.defaultdict(dict)
        for i,c in enumerate(C):
            if c['split']=='head_fit':continue
            q=c['q'];fo=c['foil'];g0=(c['split'],c['source'],c['condition'])
            for jt in JIT:
                ix=c['jitter'][str(jt)];g=g0+(str(jt),);a=agg[g];a['all'].append(1);critical=[t for t in ix if t>=0 and R0[t]['critical']]
                if critical:
                    t=critical[0];r=R0[t];v=pred[t];a['critical'].append((float(v[r['label']]-v[r['foil']]),int(v.argmax()==r['label'])));pairs[g,c['pair'],'critical'][c['role']]=float(v[r['label']]-v[r['foil']])
                if len(ix)!=len(q)or min(ix)<0:continue
                z=pred[ix];score=lambda qq:float(z[np.arange(len(q)),qq].mean());p=score(q);f=score(fo);others=[score(v)for v in c['absent']]
                a['word'].append((p,f,max(others)if others else -np.inf));pairs[g,c['pair'],'word'][c['role']]=p-f
                j=c['unrelated']
                if j is not None:
                    rr=C[j]['jitter'][str(jt)]
                    if len(rr)==len(q)and min(rr)>=0:
                        neg=float(pred[rr][np.arange(len(q)),q].mean());a['unrelated'].append((p,neg))
        result={}
        for g,a in agg.items():
            z=np.asarray(a['critical']);w=np.asarray(a['word']);u=np.asarray(a['unrelated'])
            o=dict(clips=len(a['all']),critical_n=len(z),critical_win=int((z[:,0]>0).sum())if len(z)else 0,critical_top=int(z[:,1].sum())if len(z)else 0,word_n=len(w),word_sibling_win=int((w[:,0]>w[:,1]).sum())if len(w)else 0,word_all_win=int((w[:,0]>np.maximum(w[:,1],w[:,2])).sum())if len(w)else 0,unrelated_n=len(u),unrelated_win=int((u[:,0]>u[:,1]).sum())if len(u)else 0,unrelated_auc=auc(u[:,0],u[:,1])if len(u)else None,unrelated_margin=summary(u[:,0]-u[:,1])if len(u)else dict(n=0))
            for k in ('critical','word'):
                pp=[(v[0],v[1])for (gg,_,kk),v in pairs.items()if gg==g and kk==k and len(v)==2];o[k+'_reciprocal']=dict(pairs=len(pp),both=sum(a>0 and b>0 for a,b in pp),interaction=summary([a+b for a,b in pp]),positive=sum(a+b>0 for a,b in pp))
            result['|'.join(g)]=o
        outputs[mode]=result
    out=dict(scope=d['scope'],base=TEACHER,components=d['components'],fit_paths=d['fit_paths'],held_paths=d['held_paths'],counts=d['counts'],segment_rows=len(R0),clips=len(C),arms=outputs,fit={m:J(P/(m+'-fit.json'))for m in MODES},decision='MECHANISM_PROBE_NO_PROMOTION')
    (P/'public-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
    for mode,rs in outputs.items():
        print(mode)
        for k,v in rs.items():
            if k.endswith('|0'):print(k,'critical',v['critical_win'],v['critical_n'],v['critical_reciprocal'],'word',v['word_all_win'],v['word_n'],'unrelated',v['unrelated_win'],v['unrelated_n'],v['unrelated_auc'])
if __name__=='__main__':
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    build();train();evaluate()
