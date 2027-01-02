from pathlib import Path
import json,collections,numpy as np
P=Path(__file__).resolve().parent
def main():
 d=json.loads((P/'audit-receipt.json').read_text());out={}
 for cut in (.1,.15,.2):
  rr=[r for r in d['rows']if r['cut']==cut];a=collections.Counter(r['category']for r in rr);e=collections.Counter(r['event_type']for r in rr)
  if len(rr)!=sum(v['false']for k,v in d['groups'].items()if k.endswith('|'+str(cut))):raise ValueError('callback accounting')
  unique={(r['group'],r['pair'],r['role'],r['query']):r for r in rr if 'pair'in r}
  abs_rr=[r for r in rr if r['category']in ('query_missing','foil','same','short','medium','long','pre','post')]
  out[str(cut)]=dict(callbacks=len(rr),categories=a,event_types=e,deduplicated=len(unique),unique_categories=collections.Counter(r['category']for r in unique.values()),sampled=sum(r['sampled']for r in rr),verified_absent=len(abs_rr),absent_sampled=sum(r['sampled']for r in abs_rr),exact_global=sum(r.get('global_exact',False)for r in rr if not r.get('augmented_bank')),exact_local=sum(r.get('local_exact',False)for r in rr if not r.get('augmented_bank')),near_local=sum(r.get('local_near_40ms',False)for r in rr if not r.get('augmented_bank')),expanded_global_exact=sum(r.get('global_exact',False)for r in rr if r.get('augmented_bank')),expanded_local_exact=sum(r.get('local_exact',False)for r in rr if r.get('augmented_bank')),expanded_local_near=sum(r.get('local_near_40ms',False)for r in rr if r.get('augmented_bank')),expanded_local_slope_median=float(np.median([r['local_pick_slope']for r in rr if r.get('augmented_bank')and 'local_pick_slope'in r])),expanded_global_slope_min=min(r['global_pick_slope']for r in rr if r.get('augmented_bank')),negative_slope_min=min(r['slope']for r in abs_rr),negative_slope_median=float(np.median([r['slope']for r in abs_rr])),missing_query_counts=sorted(collections.Counter(r['query']for r in rr if r['category']=='query_missing').values(),reverse=True))
 result=dict(scope=d['scope'],model_sha=d['model_sha'],stream_forwards=d['stream_forwards'],isolated_forwards=d['isolated_forwards'],max_replay_delta=d['max_replay_delta'],cuts=out)
 (P/'audit-aggregate.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
