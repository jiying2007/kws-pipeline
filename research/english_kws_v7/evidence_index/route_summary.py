"""Physical-slot and same-family across-root diagnostics, no acceptance or selection."""
import json,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent/'restore';OLD=R/'KWS-V1271-Large-Direct-Gradient';EX=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input_b'
J=lambda p:json.load(open(p))
C=J(OLD/'native/calibration.json');S=J(P/'summary.json');E=J(P/'route-eval-result.json')
out={}
for board,root in [('prior1271',OLD),('prior1269B',EX)]:
 Q=J(root/'fresh-streams.json')['queries'];rows=J(P/('route-'+board+'-rows.json'));cut=np.asarray([C['base|'+q['lane']+'|'+q['band']]for q in Q]);b={}
 for tag in ('noise','clean'):
  for arm in ('base','direct','cross'):
   a=np.load(P/('route-'+board+'-'+tag+'-'+arm+'-scores.npz'))['scores'];groups=collections.defaultdict(list);falseq=set();by=collections.defaultdict(list)
   for i,r in enumerate(rows):
    for j,q in enumerate(Q):
     pos=r['role']==0 and r['group']==q['group'];hit=bool(a[i,j]>=cut[j])
     if not pos and hit:falseq.add(j)
     if pos and r['cross_supported']:by[r['origin'],j].append(hit)
   for (origin,j),h in by.items():
    assert len(h)==2
    rootname=origin.split('|')[0].split('-')[0];groups[j].append((rootname,bool(all(h)and j not in falseq)))
   lanes=collections.defaultdict(collections.Counter)
   for j,l in groups.items():
    rootcount=len(set(x[0]for x in l));passroot=set(x[0]for x in l if x[1]);lane=Q[j]['lane'];lanes[lane].update(groups=1,two_root=int(rootcount>=2),two_root_open=int(rootcount>=2 and len(passroot)>=2))
   reg={}
   if board=='prior1271':
    c=S['deletion_regression'][0];ids=[i for i,r in enumerate(rows)if r['origin']==c['origin']]
    assert len(ids)==2
    reg=dict(hit_any=bool((a[ids,c['query']]>=cut[c['query']]).any()),hit_both=bool((a[ids,c['query']]>=cut[c['query']]).all()))
   b[tag+'|'+arm]=dict(family_coverage={k:dict(v)for k,v in lanes.items()},prior_deletion=reg)
 out[board]=b
(P/'route-summary.json').write_text(json.dumps(out,indent=2)+'\n')
for b,d in E['boards'].items():
 print(b)
 for a,r in d.items():
  print(a,{l:(r['strata'].get(l+'|pos',{}).get('qualified',0),r['strata'].get(l+'|pos',{}).get('qwin_both',0),r['strata'].get(l+'|pos',{}).get('qhit_both',0),r['qualified_open_both'].get(l,0))for l in 'AB'},r['negative_query_count'],out[b][a])
