"""Frozen V1347 heads: identical role-erased input, actual query scores.
CAL only. Scores at the same physical raw-body endpoint for splice and seam;
intact uses shared *nominal* endpoint. No thresholds tuned or applied."""
from pathlib import Path
import sys,json,collections
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import load,features,score,sha,H
from train import ids
from extent import active
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');f=P/'audio.npz'
 if sha(f)!=d['audio_sha']:raise ValueError('archive')
 Z=np.load(f);D=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']=='CAL':D[r['pair']][r['mode'],r['role']]=r
 out={};rec=[];active_only='--active' in sys.argv
 for arm in ('baseline_bce','baseline_recip','point_bce','point_recip','geometry_recip'):
  state=load(arm);g=collections.defaultdict(collections.Counter);med=collections.defaultdict(list)
  for pair,rows in D.items():
   r=rows['splice',0];Q=[ids(q) for q in r['qs']]
   e={mode:int(np.ceil(max(rows[mode,role]['span'][1]for role in (0,1))/160))for mode in ('splice','intact')};e['seam']=e['splice'];e['splice_active']=max(int(np.ceil((rows['splice',role]['span'][0]+active(Z[rows['splice',role]['key']][slice(*rows['splice',role]['span'])],-40)[1])/160)) for role in (0,1));e['seam_active']=e['splice_active']
   for mode in (('splice_active','seam_active') if active_only else ('splice','intact','seam')):
    vv=[]
    for role in (0,1):
     r=rows[mode.removesuffix('_active'),role];y=Z[r['key']]
     if H(y)!=r['pcm_sha']:raise ValueError('PCM')
     h=features(state,y);vv.append(score(state,h,[min(len(h),e[mode])],Q)[0].tolist())
    x=vv[0][0]-vv[0][1];y=vv[1][0]-vv[1][1];delta=x-y
    if mode.startswith('seam') and np.max(abs(np.array(vv[0])-vv[1]))>1e-6:raise ValueError('seam role score parity')
    k=r['root']+'|'+mode;g[k]['pairs']+=1;g[k]['both']+=int(x>0>y);g[k]['direction']+=int(delta>0);g[k]['any_absolute_positive']+=int(max(vv[0]+vv[1])>0);med[k].append([delta,abs((x+y)/2)]);rec.append(dict(arm=arm,pair=pair,mode=mode,root=r['root'],end=e[mode],logits=vv))
  out[arm]={k:dict(v,median_delta=float(np.median(np.array(med[k])[:,0])),median_abs_bias=float(np.median(np.array(med[k])[:,1])))for k,v in g.items()}
  print(arm, out[arm],flush=True)
 (P/('active-probe-aggregate.json' if active_only else 'seam-probe-aggregate.json')).write_text(json.dumps(dict(scope='CAL only, frozen historical heads, no training, no deployable event threshold; raw end vs -40dB shared active end vs nominal full sentence end',arms=out,actual_matrix_rows=len(rec)),indent=2)+'\n');(P/('active-probe-receipt.json' if active_only else 'seam-probe-receipt.json')).write_text(json.dumps(rec,separators=(',',':'))+'\n')
if __name__=='__main__':main()
