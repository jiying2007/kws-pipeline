"""Historical third-root equal-length one-phone actual paired renders.
Counterbalanced query swap with shared geometry and noise, no fit or admission."""
from pathlib import Path
import json,collections
import numpy as np,torch
from runtime import load,features,score,J,sha,H
from train import ids
P=Path(__file__).resolve().parent;R=P.parent
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);B=R/'v1308_pairs';d=J(B/'renders.json');f=B/'renders.npz';Z=np.load(f)
 if sha(f)!=d['archive_sha']:raise ValueError('archive')
 groups=collections.defaultdict(dict)
 for r in d['rows']:
  if r['source']=='little-92'and r['part']=='confirm':groups[(r['family'],r['carrier'])][r['role']]=r
 models={a:load(a)for a in ('baseline','point','geometry')};out=collections.defaultdict(collections.Counter);rec=[]
 for index,(key,rr)in enumerate(sorted(groups.items())):
  if set(rr)!={0,1}:raise ValueError('pair')
  qs=[ids(rr[i]['parts'][1])for i in (0,1)]
  if len(qs[0])!=len(qs[1])or sum(a!=b for a,b in zip(*qs))!=1:raise ValueError('minimal pair')
  x=[];ends=[]
  for i in (0,1):
   r=rr[i];y=Z[r['origin']]
   if H(y)!=r['sha']:raise ValueError('origin')
   x.append(y.astype(float));off=len(r['parts'][0])+len(r['parts'][1])-1;ends.append(r['spans'][off][1]+3200)
  N=max(map(len,x))+6400;raw=[np.pad(y,(3200,N-3200-len(y)))for y in x];end=min(N//160,int(np.ceil((max(ends)+2560)/160)))
  w=np.random.default_rng(1346000+index).normal(size=N);w*=np.sqrt(np.mean(np.stack(raw)[:,3200:-3200]**2)*10**(-.5)/np.mean(w[3200:-3200]**2));gain=min(1.,32100/max(abs(y+u).max()for y in raw for u in (0,w)))
  for cond,u in [('clean',0),('white5',w)]:
   pcm=[np.rint((y+u)*gain).astype(np.int16)for y in raw]
   for arm,s in models.items():
    vals=[score(s,features(s,y),[end],qs)[0].tolist()for y in pcm];a=vals[0][0]-vals[0][1];b=vals[1][0]-vals[1][1];c=out[arm+'|'+cond];c['pairs']+=1;c['role0_ref_wins']+=int(a>0);c['role1_ref_wins']+=int(b<0);c['both_correct']+=int(a>0>b);c['reciprocal_direction']+=int(a>b);c['same_query_preference']+=int((a>0 and b>0)or(a<0 and b<0));rec.append(dict(arm=arm,condition=cond,pair=list(key),pcm_sha=[H(y)for y in pcm],end=end,query=qs,logits=vals,delta=a-b))
 (P/'reciprocity-aggregate.json').write_text(json.dumps(dict(scope='Historical exposed Little third-generator confirm, absent from current training. 8 physical V/B minimal pairs, shared padded end/noise/gain, same-span two equal-length queries, no threshold',groups=out),indent=2)+'\n');(P/'reciprocity-receipt.json').write_text(json.dumps(rec,separators=(',',':'))+'\n');print(dict(out))
if __name__=='__main__':main()
