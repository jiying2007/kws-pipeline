"""Frozen exposed subset, four symmetric arms, no calibration."""
import collections,json,sys
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent;V=P.parent/'v1331_open_guard';sys.path.insert(0,str(V))
from gate import event,located,J,sha
def main():
 F=J(V/'frozen-cal.json');assert F['arms']['competition']['threshold']==0
 out={}
 for s in ('CAL','CHECK'):
  D=J(P/(s+'-receipt.json'));old=J(V/(s+'-receipt.json'));orig={r['key']:r for r in old['rows']};assert D['base_receipt_sha']==sha(V/(s+'-receipt.json'))
  g=collections.defaultdict(list);wr=0;maxdiff=0
  for r in D['rows']:
   o=orig[r['key']]
   for q,v in r['top']['single'].items():
    a=o['top']['competition'][q];maxdiff=max(maxdiff,abs(v['score']-a['score']));assert abs(v['score']-a['score'])<1e-9 and v['window']==a['window']
   vals={}
   for arm,tab in r['top'].items():
    rr=dict(r,top={'competition':tab});vals[arm]=event(rr,'competition',0)
   vals['greedy']=event(o,'greedy',None)
   vals['hazard_windows']=sum(x['fragment_hazard']for x in r['windows']);vals['hazard_clip']=int(vals['hazard_windows']>0);vals['kind']=r['kind']
   for k in ('all',r['root'],'family'+str(r['family'])):g[k].append(vals)
  def calc(v):
   return dict(n_pos=sum(x['kind']=='pos'for x in v),n_neg=sum(x['kind']!='pos'for x in v),hazard_windows=sum(x['hazard_windows']for x in v),hazard_clips=sum(x['hazard_clip']for x in v),arms={a:dict(collections.Counter(x[a]for x in v))for a in ('single','tied','all_max','all_sum','greedy')})
  out[s]=dict(joiner_calls=D['joiner_calls'],exact_paths=D['exact_paths'],parity_checks=D['parity_checks'],parity_maxerr=D['parity_maxerr'],winner_score_parity_maxerr=maxdiff,paths=sum(len(v)for v in D['paths'].values()),metrics={k:calc(v)for k,v in g.items()})
  vv=[v for r in D['rows']for w in r['windows']for v in w['aggregated'].values()];positive=[r for r in D['rows']if r['kind']=='pos'];out[s]['mass_comparison']=dict(query_windows=len(vv),all_max_gt_tied=sum(v['all_max']>v['tied']+1e-8 for v in vv),all_sum_gt_max=sum(v['all_sum']>v['all_max']+1e-8 for v in vv),median_true_score_gain={a:float(np.median([r['top'][a][r['body']]['score']-r['top']['single'][r['body']]['score']for r in positive]))for a in ('tied','all_max','all_sum')},tied_paths=sum(sum(len(p)==len(v[0])for p in v)for v in D['paths'].values()))
  print(s,out[s]['metrics']['all'],flush=True)
 (P/'aggregate.json').write_text(json.dumps(dict(scope='White5 carrier0 exposed 24/split; fixed threshold0, all paths literal lowercase, background unchanged, no model promotion.',splits=out),indent=2)+'\n')
if __name__=='__main__':main()
