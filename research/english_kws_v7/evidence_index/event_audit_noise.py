"""Exact PCM identity, paired physical prefix and measured post-quantization SNR."""
import json,hashlib,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_pairs(rows,get,ids,tags,nominal):
 out=collections.defaultdict(list);pfx=0
 for ident in ids:
  clean0=get(ident,0,'clean');assert len(clean0)>0
  for tag in tags:
   a=get(ident,0,tag);b=get(ident,160,tag);assert len(b)-len(a)==2560 and np.array_equal(a,b[:len(a)]);pfx+=1
   if tag=='clean':continue
   d=a.astype(np.float64)-clean0.astype(np.float64);snr=20*np.log10(np.linalg.norm(clean0.astype(float))/max(np.linalg.norm(d),1e-20));assert abs(snr-nominal[tag])<.08
   out[tag].append(float(snr))
 return dict(prefix_pairs=pfx,measured_snr={k:dict(n=len(v),min=min(v),max=max(v),mean=float(np.mean(v)))for k,v in out.items()})
T=J(P/'capture-receipt.json');Z=np.load(P/'event-train-pcm.npz');assert sha(P/'event-train-pcm.npz')==T['pcm_sha'];rows={f"{r['i']}|{r['offset']}|{r['tag']}":r for r in T['rows']}
def gt(i,off,tag):
 k=f'{i}|{off}|{tag}';x=Z[k];assert h(x)==rows[k]['pcm_sha'];return x
train=verify_pairs(rows,gt,sorted({r['i']for r in T['rows']}),['clean','noise1','noise2'],{'noise1':10,'noise2':15})
H=J(P/'hold-receipt.json');Y=np.load(P/'event-hold-pcm.npz');assert sha(P/'event-hold-pcm.npz')==H['pcm_sha'];R=J(P/'hold-rows.json');ix={(r['origin'],r['offset']):i for i,r in enumerate(R)}
def gh(o,off,tag):
 i=ix[o,off];x=Y[f'{i}|{tag}'];assert h(x)==R[i][tag+'_pcm_sha'];return x
hold=verify_pairs(R,gh,sorted({r['origin']for r in R}),['clean','hold'],{'hold':10})
(P/'noise-audit.json').write_text(json.dumps(dict(train=train,hold=hold),indent=2)+'\n');print(train,hold)
