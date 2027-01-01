"""Fresh equal-length query reciprocal diagnostics, no held feedback.
CAL or LOCKED, binding frozen calibration for latter."""
from pathlib import Path
import sys,json,collections
import numpy as np,torch
from runtime import load,features,score,J,sha,H
from train import ids
P=Path(__file__).resolve().parent
def main():
 split=sys.argv[1]
 if split not in ('CAL','LOCKED'):raise ValueError('split')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');a=P/'audio.npz'
 if sha(a)!=d['audio_sha']:raise ValueError('PCM archive')
 Z=np.load(a);arms=('baseline_bce','baseline_recip','point_bce','point_recip','geometry_recip')
 if split=='LOCKED':
  c=J(P/'calibration.json')
  if c['manifest_sha']!=sha(P/'manifest.json')or c['fit_sha']!={a:sha(P/(a+'-fit.json'))for a in arms}:raise ValueError('freeze')
 D=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']==split:D[r['pair'],r['condition']][r['role']]=r
 out={};rec=[]
 for arm in arms:
  s=load(arm);g=collections.defaultdict(collections.Counter)
  for k,rr in D.items():
   if set(rr)!={0,1}:raise ValueError('pair')
   r=rr[0];q=[ids(v)for v in r['qs']];e=r['common_end'];vv=[]
   for role in (0,1):
    y=Z[rr[role]['key']]
    if H(y)!=rr[role]['pcm_sha']:raise ValueError('PCM')
    vv.append(score(s,features(s,y),[e],q)[0].tolist())
   x=vv[0][0]-vv[0][1];y=vv[1][0]-vv[1][1];gk=r['root']+'|'+k[1];c=g[gk];c['pairs']+=1;c['role0_correct']+=int(x>0);c['role1_correct']+=int(y<0);c['both_correct']+=int(x>0>y);c['direction']+=int(x>y);c['same_query']+=int((x>0 and y>0)or(x<0 and y<0));c['absolute_both_correct_only']+=int(vv[0][0]>0>=vv[0][1] and vv[1][1]>0>=vv[1][0]);rec.append(dict(arm=arm,group=gk,pair=list(k),pcm_sha=[rr[i]['pcm_sha']for i in (0,1)],logits=vv,interaction=x-y))
  out[arm]=g;print(split,arm,dict(g),flush=True)
 (P/(split.lower()+'-paired-aggregate.json')).write_text(json.dumps(dict(scope='new ordinary actual minimal pairs; same 2x2 questions, shared end/noise/gain; no threshold or fitting',arms=out),indent=2)+'\n');(P/(split.lower()+'-paired-receipt.json')).write_text(json.dumps(rec,separators=(',',':'))+'\n')
if __name__=='__main__':main()
