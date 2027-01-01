"""Actual physical CHECK identical prefix, modified future; local audio logits only."""
from pathlib import Path
import sys,json
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,extract,sha,H
from local_model import Local
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');Z=np.load(P/'check-audio.npz');base,mu,sd,esh=load_encoder('baseline');models={'frozen':base}
 for a in ('scratch_dense','warm_dense','warm_pair'):
  f=P/(a+'-model.pt');fit=J(P/(a+'-fit.json'))
  if sha(f)!=fit['sha']:raise ValueError('weight')
  m=Local(64).eval();m.load_state_dict(torch.load(f,weights_only=True));models[a]=m
 rows=[r for r in d['rows']if r['split']=='CHECK'and r['condition']=='clean'and r['role']==0][::12];out={}
 for a,m in models.items():
  mh=ml=0.
  for r in rows:
   y=Z[r['pcm_key']]
   if H(y)!=r['pcm_sha']:raise ValueError('PCM')
   n=(len(y)//320)*160;z=y.copy();z[n:]=np.random.default_rng(1352+r['pair']).integers(-30000,30001,len(z)-n,dtype=np.int16)
   if not np.array_equal(y[:n],z[:n]):raise ValueError('prefix')
   x0=(extract(y)-mu)/sd;x1=(extract(z)-mu)/sd
   with torch.no_grad():
    l0,h0=m(torch.tensor(x0)[None],True);l1,h1=m(torch.tensor(x1)[None],True)
   e=n//160;ml=max(ml,float((l0[:,:e]-l1[:,:e]).abs().max()));mh=max(mh,float((h0[:,:e]-h1[:,:e]).abs().max()))
  if max(mh,ml)>1e-6:raise ValueError('future')
  out[a]=dict(fixtures=len(rows),max_hidden_delta=mh,max_logit_delta=ml)
 (P/'prefix-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
