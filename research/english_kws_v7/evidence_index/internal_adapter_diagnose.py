"""Per-physical-slot two-crop events and negative strata: no target claims."""
import json,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
R=P.parent/'restore/KWS-V1271-Large-Direct-Gradient'
J=lambda p:json.load(open(p))
Q=J(R/'fresh-streams.json')['queries'];cut=J(R/'native/calibration.json')
result={}
for board in ('fresh10','clean'):
 rows=J(P/(board+'-rows.json'));out={}
 for arm in ('base','unanchored','anchored','paired'):
  s=np.load(P/(board+'-'+arm+'-scores.npz'))['scores'];assert s.shape==(len(rows),len(Q))
  by=collections.defaultdict(list)
  for i,r in enumerate(rows):
   for j,q in enumerate(Q):
    k='base|'+q['lane']+'|'+q['band'];same=r['group']==q['group'];role=r['role']
    cat=('positive' if role==0 else {1:'substitution',2:'deletion',3:'body_only'}[role]) if same else 'other_query'
    by[r['origin'],j].append((cat,bool(r['cross_supported']),bool(s[i,j]>=cut[k]),bool(np.isfinite(s[i,j]))))
  counts=collections.defaultdict(collections.Counter)
  for (_,j),v in by.items():
   assert all(x[:2]==v[0][:2]for x in v)
   cat,qual,_,_=v[0];lane=Q[j]['lane'];k=lane+'|'+cat
   counts[k].update(n=1,any_hit=int(any(x[2]for x in v)),all_hit=int(all(x[2]for x in v)),qualified=int(qual),qual_any_hit=int(qual and any(x[2]for x in v)),qual_all_hit=int(qual and all(x[2]for x in v)),any_finite=int(any(x[3]for x in v)),all_finite=int(all(x[3]for x in v)),qual_all_finite=int(qual and all(x[3]for x in v)))
  out[arm]={k:dict(v)for k,v in counts.items()}
 result[board]=out
(P/'strata.json').write_text(json.dumps(result,indent=2)+'\n')
