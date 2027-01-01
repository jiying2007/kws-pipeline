"""Post-freeze mechanism audit; no gate fit or change."""
import collections,json
from pathlib import Path
import numpy as np
from gate import event,J,sha,ARMS
P=Path(__file__).resolve().parent
def main():
 F=J(P/'frozen-cal.json');out={}
 for s in ('CAL','CHECK'):
  D=J(P/(s+'-receipt.json'));assert D['protocol_sha']==F['protocol_sha'];g=collections.defaultdict(list)
  for r in D['rows']:
   rr=dict(kind=r['kind'],query=r['query'],body=r['body'],greedy_event=event(r,'greedy',None),greedy_text=r['free']['decoded'],fragment=sum(x['fragment']for x in r['grid']),event={arm:event(r,arm,F['arms'][arm]['threshold'])for arm in ARMS},query_scores={arm:r['top'][arm].get(r['query'],{}).get('score')for arm in ARMS})
   for k in ('all',r['condition'],r['root'],'family'+str(r['family'])):g[k].append(rr)
  res={}
  for k,v in g.items():
   pos=[r for r in v if r['kind']=='pos'];neg=[r for r in v if r['kind']=='suffix'];d={}
   for a in ARMS:
    e=lambda r:r['event'][a];d[a]=dict(hits_greedy_missed=sum(e(r)=='hit'and r['greedy_event']!='hit'for r in pos),lost_greedy_hits=sum(e(r)!='hit'and r['greedy_event']=='hit'for r in pos),suffix_false_on_native_false=sum(e(r)=='false_suffix'and r['greedy_event']=='false_suffix'for r in neg),suffix_native_false_rejected=sum(e(r)=='reject_suffix'and r['greedy_event']=='false_suffix'for r in neg),new_suffix_false=sum(e(r)=='false_suffix'and r['greedy_event']!='false_suffix'for r in neg),median_pos_query_score=float(np.median([r['query_scores'][a]for r in pos if r['query_scores'][a] is not None]))if any(r['query_scores'][a]is not None for r in pos)else None,median_suffix_query_score=float(np.median([r['query_scores'][a]for r in neg if r['query_scores'][a] is not None]))if any(r['query_scores'][a]is not None for r in neg)else None)
   res[k]=dict(n_pos=len(pos),n_suffix=len(neg),native_suffix_false=sum(r['greedy_event']=='false_suffix'for r in neg),fragment_clips=sum(r['fragment']>0 for r in v),fragment_windows=sum(r['fragment']for r in v),arms=d)
  out[s]=res;print(s,res['all'])
 (P/'diagnostic-aggregate.json').write_text(json.dumps(dict(scope='Post-freeze paired outcome diagnostic; no threshold or model changes.',splits=out),indent=2)+'\n')
if __name__=='__main__':main()
