"""Read-only post-freeze evaluation, including paired foil and unrelated risks."""
import collections,json
from pathlib import Path
from gate import event,located,J,sha
import numpy as np
P=Path(__file__).resolve().parent
def main():
 F=J(P/'frozen-cal.json');design=J(P/'design.json');fams={f['family']:f for f in design['families']};out={}
 for s in ('CAL','CHECK'):
  D=J(P/(s+'-receipt.json'));assert D['protocol_sha']==F['protocol_sha'];rows=D['rows'];res={}
  for arm in ('empty_only','competition'):
   th=F['arms'][arm]['threshold'];g=collections.defaultdict(list)
   for r in rows:
    q,v=min(r['top'][arm].items(),key=lambda kv:(-kv[1]['score'],kv[0]));own=r['kind']=='pos';accepted=th is not None and v['score']>=th;foil=next((w for w in fams[r['family']]['words']if w!=r['body']),None)if own else None
    absent=[(w,t)for w,t in r['top'][arm].items()if not own or w!=r['body']]
    x=dict(own=own,winner=q,score=v['score'],winner_correct=own and q==r['body'],located=own and q==r['body'] and located(v['window'],r['body_interval']),accepted=accepted,accepted_foil=bool(accepted and own and q==foil),accepted_other=bool(accepted and own and q not in (r['body'],foil)),foil_exceeds=bool(own and th is not None and r['top'][arm][foil]['score']>=th),absent_count=len(absent),absent_exceeds=sum(th is not None and t['score']>=th for w,t in absent),any_absent=any(th is not None and t['score']>=th for w,t in absent),score_own=None if not own else r['top'][arm][r['body']]['score'],score_foil=None if not own else r['top'][arm][foil]['score'],event=event(r,arm,th))
    for k in ('all',r['condition'],r['root'],'family'+str(r['family'])):g[k].append(x)
   res[arm]={k:dict(n=len(v),top1=sum(x['winner_correct']for x in v),top1_located=sum(x['located']for x in v),accepted_foil=sum(x['accepted_foil']for x in v),accepted_other=sum(x['accepted_other']for x in v),foil_exceeds=sum(x['foil_exceeds']for x in v),absent_exceeds=sum(x['absent_exceeds']for x in v),absent_count=sum(x['absent_count']for x in v),any_absent=sum(x['any_absent']for x in v),median_score_pos=float(np.median([x['score_own']for x in v if x['own']]))if any(x['own']for x in v)else None,median_score_neg=float(np.median([x['score']for x in v if not x['own']]))if any(not x['own']for x in v)else None)for k,v in g.items()}
  out[s]=res
 (P/'diagnostic-aggregate.json').write_text(json.dumps(dict(scope='Postfreeze observed winner and absent queries. Threshold exceeds before single-clip arbitration are not actual callback counts. No threshold change.',splits=out),indent=2)+'\n')
 for s,v in out.items():
  for arm,o in v.items():print(s,arm,o['all'])
if __name__=='__main__':main()
