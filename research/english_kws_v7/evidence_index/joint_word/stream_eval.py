"""Warm continuous diagnostic, append-only to frozen clip protocol.
All rising qualifying runs emitted, 3 frames, no cooldown/hidden warm-up.
Nominal end <= callback <= end+500 ms strict timing, not real acoustic truth.
"""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from joint import Joint
from train import load,J,sha
from features import extract
P=Path(__file__).resolve().parent
def runs(z,n=3):
    count=0;out=[]
    for i,v in enumerate(z):
        count=count+1 if v>=0 else 0
        if count==n:out.append((i+1)*160)
    return out
def match(events,intents):
    # Same query only; nonoverlapping intent windows prevalidated.
    used=set();hit=0;duplicates=0;early=0;other=0
    for t,q in sorted(events):
        candidates=[i for i,(s,e,qi)in enumerate(intents)if qi==q and e<=t<=e+8000]
        if len(candidates)>1:raise ValueError('overlapping same query intent')
        if candidates:
            i=candidates[0]
            if i in used:duplicates+=1
            else:used.add(i);hit+=1
        elif any(q==qi and s<=t<e for s,e,qi in intents):early+=1
        else:other+=1
    return dict(hits=hit,intents=len(intents),miss=len(intents)-hit,duplicate=duplicates,early=early,other_false=other,callbacks=len(events))
def main():
    torch.set_num_threads(3);D,X=load();F=J(P/'fit.json');raw=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==raw['archive_sha'];fam=sorted(k for k,v in D['families'].items()if v['split']=='CHECK');labels=[(k,j)for k in fam for j in (0,1)];q=torch.tensor([[D['families'][k]['queries'][j]for k,j in labels]],dtype=torch.float32)
    mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);rng=np.random.default_rng(1337003);boards=[]
    for cond in ('clean','white5'):
        rr=[r for r in raw['rows']if r['condition']==cond]
        rr=[rr[i]for i in rng.permutation(len(rr))]
        for k in range(0,len(rr),8):
            parts=[];intents=[];clips=[];off=0
            for r in rr[k:k+8]:
                a=Z[r['key']];assert hashlib.sha256(a.tobytes()).hexdigest()==r['pcm_sha'];p=np.pad(a,(0,(-len(a))%160));s,e=r['body_interval'];j=labels.index((fam[r['family']],r['role']));intents.append((off+s,off+e,j));clips.append((r['key'],off,len(p)));parts.extend([p,np.zeros(4000,np.int16)]);off+=len(p)+4000
            a=np.concatenate(parts);boards.append(dict(condition=cond,pcm_sha=hashlib.sha256(a.tobytes()).hexdigest(),x=(extract(a)-mu)/sd,intents=intents,clips=clips,samples=len(a)))
    out={};details={}
    for arm,fit in F['arms'].items():
        m=Joint().eval();f=P/(arm+'-model.pt');assert sha(f)==fit['model_sha'];m.load_state_dict(torch.load(f,weights_only=True)['state']);rr=[];strict=[]
        with torch.inference_mode():
            for b in boards:
                a=b['x'];a=np.repeat(a.mean(1,keepdims=True),40,axis=1)if arm=='energy_boundary'else a
                z=m(torch.from_numpy(a[None]),q)[0].numpy();events=[(t,j)for j in range(len(labels))for t in runs(z[j,:,0])];r=match(events,b['intents']);r.update(condition=b['condition'],samples=b['samples'],pcm_sha=b['pcm_sha'],events=sorted(events),intent_rows=b['intents'],clips=b['clips']);rr.append(r)
            for r in [r for r in D['rows']if r['split']=='CHECK']:
                a=X[r['key']];a=np.repeat(a.mean(1,keepdims=True),40,axis=1)if arm=='energy_boundary'else a
                z=m(torch.from_numpy(a[None]),q)[0].numpy();i=labels.index((r['family'],r['role']));ts=runs(z[i,:,0]);s,e=r['span'];strict.append(dict(condition=r['condition'],first_end_hit=bool(ts and e<=ts[0]<=e+8000),later_end_hit=any(e<=t<=e+8000 for t in ts),runs=len(ts),early=sum(t<e for t in ts)))
        def agg(v):return {k:sum(r[k]for r in v)for k in ['hits','intents','miss','duplicate','early','other_false','callbacks','samples']}
        out[arm]=dict(warm_all=agg(rr),warm_clean=agg([r for r in rr if r['condition']=='clean']),warm_white5=agg([r for r in rr if r['condition']=='white5']),cold_first_end_hit=sum(r['first_end_hit']for r in strict),cold_any_end_hit=sum(r['later_end_hit']for r in strict),cold_early_runs=sum(r['early']for r in strict),cold_runs=sum(r['runs']for r in strict));details[arm]=dict(streams=rr,cold=strict);print(arm,out[arm],flush=True)
    (P/'stream-aggregate.json').write_text(json.dumps(dict(arms=out,scope='Exposed CHECK, nominal end only, 24 continuous streams 192 intents, 0.25s gaps and no hidden warmup. No natural-hour FAR.'),indent=2)+'\n');(P/'stream-receipt.json').write_text(json.dumps(dict(arms=details,fit_sha=sha(P/'fit.json'),labels=labels),indent=2)+'\n')
if __name__=='__main__':main()
