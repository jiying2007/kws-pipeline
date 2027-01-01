"""Actual byte-identical CAL prefixes, no future effect; host diagnostic."""
import sys,json
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,sha,H
from runtime import features,score
from head import Head
from train import ids
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');Z=np.load(P/'audio.npz');t=J(P/'hidden-receipt.json');enc,mu,sd,s=load_encoder('baseline');out={}
 for a in ('endpoint','grid'):
  f=P/(a+'-head.pt');fit=J(P/(a+'-fit.json'))
  if sha(f)!=fit['head_sha']:raise ValueError('head')
  h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True));st=h,enc,mu,sd,np.array(t['mean'],np.float32),np.array(t['std'],np.float32)
  r0=[r for r in d['rows']if r['split']=='CAL'and r['condition']=='clean'and r['role']==0][::6];mh=ms=0.
  for r in r0:
   x=Z[r['key']]
   if H(x)!=r['pcm_sha']:raise ValueError('PCM')
   e=min(len(x)//160-5, r['common_end']);n=e*160;y=x.copy();y[n:]=np.random.default_rng(1350+r['pair']).integers(-30000,30001,len(y)-n,dtype=np.int16)
   if not np.array_equal(x[:n],y[:n]):raise ValueError('prefix')
   f,g=features(st,x),features(st,y);mh=max(mh,float(np.max(abs(f[:e]-g[:e]))));qs=[ids(v)for v in r['qs']];ms=max(ms,float(np.max(abs(score(st,f,[e],qs)-score(st,g,[e],qs)))))
  if mh>1e-6 or ms>1e-6:raise ValueError('future dependence')
  out[a]=dict(fixtures=len(r0),max_hidden_delta=mh,max_score_delta=ms)
 (P/'prefix-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
