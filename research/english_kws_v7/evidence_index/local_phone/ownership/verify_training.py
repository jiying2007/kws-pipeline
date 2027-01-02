"""Verify retained TRAIN schedule and lexical/PCM boundary; actual same-prefix fixtures."""
from pathlib import Path
import sys,json,collections,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone'
from train_data import J,sha,H,ids
sys.path.insert(0,str(P))
from evaluate import models
from mine import lexical
def main():
 d=J(B/'manifest.json');F=J(P/'feature-receipt.json');D=J(P/'check-manifest.json');S=J(P/'schedule.json');sel=J(P/'check-selection.json')
 tr=[r for r in d['rows']if r['split']=='TRAIN'];W={w for r in tr for w in r['words']};Q={ids(q)for r in tr for q in r['qs']};nw={w for r in sel['families']for w in r['words']};nq={ids(q)for r in sel['families']for q in r['phones']}
 prev=J(R/'v1355_segmental/check-selection.json')['families'];W.update(w for r in prev for w in r['words']);Q.update(ids(q)for r in prev for q in r['phones'])
 if W&nw or Q&nq or {r['pcm_sha']for r in F['feature_rows']}&{r['pcm_sha']for r in D['rows']}:raise ValueError('split')
 if F['source_manifest']!=sha(B/'manifest.json')or D['selection_sha']!=sha(P/'check-selection.json'):raise ValueError('source')
 V={(r['pair'],r['mode'],r['role']):r for r in F['feature_rows']}
 if len(V)!=4104:raise ValueError('features')
 counts=collections.Counter()
 for batch in S:
  if len(batch)!=8 or sum(V[p,c,0]['root']=='piper'for p,c in batch)!=4:raise ValueError('schedule')
  for p,c in batch:
   for i in (0,1):
    counts['examples']+=1;counts['valid_frames']+=V[p,c,i]['valid_frames']
 for a in ('hard','hard_compete'):
  f=J(P/(a+'-fit.json'))
  if f['updates']!=len(S)or f['sha']!=sha(P/(a+'-model.pt'))or any(f['counts'][k]!=v for k,v in counts.items()):raise ValueError('counts')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ms,mu,sd,fits=models();Z=np.load(P/'check-audio.npz');mx=0.;n=0
 from train_data import extract
 for r in D['rows'][::12]:
  y=Z[r['pcm_key']];cut=len(y)//320*160;z=y.copy();z[cut:]=0
  a=(extract(y)-mu)/sd;b=(extract(z)-mu)/sd;T0=cut//160
  if not np.array_equal(a[:T0],b[:T0]):raise ValueError('prefix feature')
  for m in ms.values():
   with torch.no_grad():u=m(torch.tensor(a)[None])[:,:T0];v=m(torch.tensor(b)[None])[:,:T0]
   m0=float((u-v).abs().max());mx=max(mx,m0);n+=1
   if m0>1e-5:raise ValueError('future leak')
 print('schedule',dict(counts),'fresh words',len(nw),'query',len(nq),'prefix cases',n,'max',mx)
if __name__=='__main__':main()
