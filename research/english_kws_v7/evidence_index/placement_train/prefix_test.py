"""Actual CAL byte-identical prefixes with altered future; no LOCKED scoring."""
from pathlib import Path
import sys,json
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1348_owned_body';sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,sha,H
from runtime import features,score
from train import ids
from head import Head
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(D/'manifest.json');Z=np.load(D/'audio.npz');tr=J(P/'features-receipt.json');enc,mu,sd,e=load_encoder('baseline');out={}
 for arm in ('intact','splice','mixed'):
  f=P/(arm+'-head.pt');fit=J(P/(arm+'-fit.json'))
  if sha(f)!=fit['head_sha']:raise ValueError('head')
  h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True));state=h,enc,mu,sd,np.array(tr['mean'],np.float32),np.array(tr['std'],np.float32)
  rows=[r for r in d['rows']if r['split']=='CAL'and r['mode']=='intact'and r['role']==0][::4];m=mx=0.
  for r in rows:
   x=Z[r['key']]
   if H(x)!=r['pcm_sha']:raise ValueError('PCM')
   e=min(len(x)//160-5,int(r['span'][1]//160));n=e*160;y=x.copy();y[n:]=np.random.default_rng(1349+r['pair']).integers(-30000,30001,len(y)-n,dtype=np.int16)
   if not np.array_equal(x[:n],y[:n]):raise ValueError('prefix')
   a,b=features(state,x),features(state,y);vv=float(np.max(abs(a[:e]-b[:e])));m=max(m,vv);q=[ids(p)for p in r['qs']];v=float(np.max(abs(score(state,a,[e],q)-score(state,b,[e],q))));mx=max(mx,v)
  if m>1e-6 or mx>1e-6:raise ValueError('future change')
  out[arm]=dict(fixtures=len(rows),max_hidden_delta=m,max_score_delta=mx)
 (P/'prefix-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
