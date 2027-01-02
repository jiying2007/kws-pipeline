"""Matched lexical contrasts on identical root/voice/context/condition, threshold free."""
import json,collections,numpy as np
from pathlib import Path
from fixed_prepare import J,sha
P=Path(__file__).resolve().parent
def main():
 m=J(P/'feature-receipt.json');r=m['rows'];obs={z['key']:z for z in J(P/'observer-receipt.json')['rows']};out={}
 for arm in ('compact','tdt'):
  f=P/(arm+'-scores.npy');assert sha(f)==J(P/(arm+'-fit.json'))['score_sha'];z=np.load(f);groups=collections.defaultdict(list)
  for i,x in enumerate(r):
   if x['mode']not in ('oracle','negative_end')or x['split']=='TRAIN'or not x['whole_support']:continue
   groups[x['split'],x['root'],x['condition'],x['source'],x['ctx']].append((i,x))
  g=collections.defaultdict(collections.Counter)
  for key,a in groups.items():
   for i,x in a:
    q=x['label']
    if q<0:continue
    for mode in ('all','admitted'):
     if mode=='admitted'and not obs[x['origin']]['admitted']:continue
     for s in ('same_prefix','cross_mix','easy','carrier_only','opposite_positive'):
      v=[(j,y)for j,y in a if (y['label']==1-q if s=='opposite_positive'else y['stratum']==s) and (mode=='all'or obs[y['origin']]['admitted'])]
      if not v:continue
      k='|'.join((arm,*key[:3],mode,str(q),s));c=g[k];c['pairs']+=1;c['win']+=int(z[i,q]>max(z[j,q]for j,y in v));c['same_sign_ref']+=int(z[i,q]>0)
  out.update(g)
 (P/'oracle-pair-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
