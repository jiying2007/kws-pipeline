"""Aggregate crossed context bias versus paired acoustic separation; no tuning."""
import collections,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.load(open(p))
def main():
 D=J(P/'receipt.json');G=collections.defaultdict(list);diffs=collections.defaultdict(list)
 for r in D['rows']:
  A,B=r['words'];matched=['tell me','now say'][r['carrier']];swapped=['now say','tell me'][r['carrier']]
  for mode,pre in [('matched',matched),('swapped',swapped),('blank','blank')]:
   for policy in ('final_blank','terminal_label'):
    m=r['masses'];v=[m[str(i)][pre]for i in (0,1)]
    delta=[a[A][policy]-a[B][policy]for a in v];bias=sum(delta)/2;sep=delta[0]-delta[1]
    correct=[delta[0]>0,delta[1]<0];ref_vs_empty=[v[i][w][policy]>v[i]['empty'][policy]for i,w in enumerate((A,B))]
    x=dict(correct=sum(correct),complete=all(correct),positive_sep=sep>0,sep=sep,bias=bias,abs_bias=abs(bias),guard_correct=sum(c and e for c,e in zip(correct,ref_vs_empty)),ref_gt_empty=sum(ref_vs_empty),margin_ref_empty=[v[i][w][policy]-v[i]['empty'][policy]for i,w in enumerate((A,B))])
    for k in (r['condition'],r['condition']+'|'+r['dataset'],r['condition']+'|'+r['root'],r['condition']+'|family'+str(r['family'])):G[k,mode,policy].append(x)
  for mode,pre in [('matched',matched),('swapped',swapped),('blank','blank')]:
   v=[r['masses'][str(i)][pre]for i in (0,1)]
   delta=lambda policy:[a[A][policy]-a[B][policy]for a in v]
   a=delta('final_blank');b=delta('terminal_label')
   diff=sum((x>0)!=(y>0)for x,y in zip(a,b));diffs[r['condition'],mode].append(diff)
 def summary(v):return dict(pairs=len(v),correct=sum(x['correct']for x in v),complete=sum(x['complete']for x in v),positive_sep=sum(x['positive_sep']for x in v),median_sep=float(np.median([x['sep']for x in v])),median_abs_bias=float(np.median([x['abs_bias']for x in v])),guard_correct=sum(x['guard_correct']for x in v),ref_gt_empty=sum(x['ref_gt_empty']for x in v),median_ref_minus_empty=float(np.median([y for x in v for y in x['margin_ref_empty']])))
 res={'scope':'Exposure diagnostic: fixed token path, pair-union nominal window; reference-vs-empty comparison is not an open-set calibrated guard. Six lexical families repeated across roots/carriers/noise.', 'joiner_calls':D['joiner_calls'], 'pairs':len(D['rows']),'metrics':{'|'.join(k):summary(v)for k,v in G.items()},'terminal_flip':{'|'.join(k):sum(v)for k,v in diffs.items()}}
 (P/'aggregate.json').write_text(json.dumps(res,indent=2)+'\n')
 for con in ('clean','white5','protected0'):
  for mode in ('matched','swapped','blank'):
   for policy in ('final_blank','terminal_label'):
    k='|'.join((con,mode,policy));print(k,res['metrics'][k])
 print('terminal rule flips',res['terminal_flip'])
if __name__=='__main__':main()
