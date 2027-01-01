"""V1353 frozen CHECK: timing sensitivity and complete ordered open evidence.
No fitting, target audio, or product acceptance. All unsupported rows retained."""
from pathlib import Path
import sys,json,collections,hashlib
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone'
sys.path.insert(0,str(B));sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,extract,sha,H
from local_model import Local,PHONES
import torch
from torch.nn.functional import log_softmax
J=lambda p:json.loads(p.read_text())
ARMS=('frozen','scratch_dense','warm_dense','warm_pair')
def ordered(lp,q):
    # Full ordered one-slot-per-phone mass, divided by combinatorial path count.
    if len(lp)<len(q):return None
    e=lp[:,q];d=e[:,0].copy()
    for j in range(1,e.shape[1]):
        d=e[:,j]+np.r_[-np.inf,np.logaddexp.accumulate(d)[:-1]]
    return float((np.logaddexp.reduce(d)-(sum(np.log(np.arange(len(lp)-len(q)+1,len(lp)+1)))-sum(np.log(np.arange(1,len(q)+1)))))/len(q))
def diagnostic(lp,r,queries):
    q=queries[r['family']][r['role']];foil=queries[r['family']][1-r['role']];p=np.exp(lp)
    t=(np.arange(len(lp))+1)*160-640;off=r['mark_offset'];ret={'positions':[],'paths':None}
    for k,i in enumerate(q):
        if not r['qualified'] or len(r['body_marks'])!=len(q):ret['positions'].append(None);continue
        a,b,_=r['body_marks'][k];a+=off;b+=off
        if b<=a:ret['positions'].append(None);continue
        v=(t>=a-2560)&(t<b+2560)
        if not v.any():ret['positions'].append(None);continue
        peak=np.where(v)[0][np.argmax(p[v,i])];s={}
        for lag in (-1280,-640,0,640,1280):
            m=(t>=a+lag)&(t<b+lag)
            s[str(lag)]=None if not m.any() else [float(p[m,i].mean()),int(p[m].mean(0).argmax())==i,float(p[m,foil[k]].mean())]
        inside=(t>=a)&(t<b)
        s['peak']=[float(p[peak,i]),int(t[peak]-round((a+b)/2)),bool(inside[peak]),int(p[peak].argmax())==i]
        ret['positions'].append(s)
    if r['span'] is not None:
        a,b=r['span'];mask=(t>=a+off)&(t<b+off);n=int(mask.sum())
        if n>=len(q):
            # All same-length unrelated queries, not a convenient single comparator.
            candidates=[z for k,zs in queries.items() for z in zs if len(z)==len(q)]
            scores={tuple(z):ordered(lp[mask],z) for z in candidates}
            other=[v for z,v in scores.items() if z!=tuple(q)and z!=tuple(foil)]
            # equal-length pre-body physical interval, if available
            ii=np.where(mask)[0];i=ii[0];sham=ordered(lp[i-n:i],q) if i>=n else None
            if other:ret['paths']=[scores[tuple(q)],scores[tuple(foil)],max(other),sham,n,len(other)]
    return ret
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(B/'manifest.json');f=B/'check-audio.npz';Z=np.load(f)
    if sha(f)!=d['sources']['check']:raise ValueError('PCM archive')
    m,mu,sd,base=load_encoder('baseline');models={'frozen':m};fits={'frozen':base}
    for a in ARMS[1:]:
        fit=J(B/(a+'-fit.json'));fp=B/(a+'-model.pt')
        if sha(fp)!=fit['sha'] or fit['base_encoder_sha']!=base or fit['manifest_sha']!=sha(B/'manifest.json'):raise ValueError('fit')
        m=Local(64).eval();m.load_state_dict(torch.load(fp,weights_only=True));models[a]=m;fits[a]=fit['sha']
    rows=[r for r in d['rows']if r['split']=='CHECK'];qs={r['family']:[[PHONES.index(x.rstrip('012'))for x in q]for q in r['qs']]for r in rows};recs=[]
    for r in rows:
        y=Z[r['pcm_key']]
        if H(y)!=r['pcm_sha']:raise ValueError('PCM')
        x=(extract(y)-mu)/sd
        for a,m in models.items():
            with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
            v=diagnostic(lp,r,qs);recs.append(dict(arm=a,key=r['pcm_key'],family=r['family'],pair=r['pair'],role=r['role'],condition=r['condition'],root=r['root'],critical=r['critical'],qualified=r['qualified'],pcm_sha=r['pcm_sha'],**v))
    (P/'posterior-receipt.json').write_text(json.dumps(dict(fits=fits,model_forwards=len(recs),manifest_sha=sha(B/'manifest.json'),rows=recs),separators=(',',':'))+'\n')
    print('actual forwards',len(recs),flush=True)
if __name__=='__main__':main()
