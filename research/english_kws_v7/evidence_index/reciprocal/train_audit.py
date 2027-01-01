"""Exposed TRAIN true reciprocal score audit, not acceptance."""
from pathlib import Path
import json,collections,sys
import numpy as np,torch
from runtime import load,score,J,sha,H
from train import ids
P=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');D=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']=='TRAIN'and r['condition']in ('clean','white5'):D[r['pair'],r['condition']][r['role']]=r
 out={}
 for arm in ('baseline_bce','baseline_recip','point_bce','point_recip','geometry_recip'):
  source=arm.rsplit('_',1)[0];s=load(arm);t=J(P/'hidden-receipt.json')[source];a=P/(source+'-train-hidden.npz')
  if sha(a)!=t['archive_sha']:raise ValueError('hidden')
  Z=np.load(a);meta={r['key']:r for r in t['rows']};mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32);g=collections.defaultdict(collections.Counter)
  for k,rr in D.items():
   r=rr[0];qs=[ids(v)for v in r['qs']];e=r['common_end'];vv=[]
   for role in (0,1):
    key=rr[role]['key'];h=Z[key]
    if H(h)!=meta[key]['hidden_sha']:raise ValueError('hidden SHA')
    vv.append(score(s,(h-mu)/sd,[e],qs)[0].tolist())
   x=vv[0][0]-vv[0][1];y=vv[1][0]-vv[1][1];c=g[r['root']+'|'+k[1]];c['pairs']+=1;c['both_correct']+=int(x>0>y);c['direction']+=int(x>y);c['same_query']+=int((x>0 and y>0)or(x<0 and y<0));c['absolute_both_correct_only']+=int(vv[0][0]>0>=vv[0][1] and vv[1][1]>0>=vv[1][0])
  out[arm]=g;print(arm,dict(g),flush=True)
 (P/'train-audit-aggregate.json').write_text(json.dumps(dict(scope='exposed TRAIN clean/white5 reciprocal score audit',arms=out),indent=2)+'\n')
if __name__=='__main__':main()
