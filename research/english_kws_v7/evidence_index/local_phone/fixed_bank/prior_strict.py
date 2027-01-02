"""Derived endpoint audit only, preserves V1376 published matches."""
import json,collections
from pathlib import Path
P=Path(__file__).resolve().parent
a=json.loads((P.parent/'v1376_occurrence/private-fixed-bank.json').read_text());out={}
for arm in ('base','control','occurrence','timing'):
 for mode in ('global_same_bank','per_query'):
  rr=[r for r in a if (r['arm'],r['mode'],r['split'])==(arm,mode,'LOCKED')];l=[v for r in rr for v in r['latency_ms']]
  out['|'.join((arm,mode))]=dict(permissive=len(l),nominal_end_or_later=sum(v>=0 for v in l),early=sum(v<0 for v in l),post80=sum(v>=80 for v in l))
(P/'prior-strict-aggregate.json').write_text(json.dumps(dict(scope='derived from original sample clock proxy; not acoustic truth or first-callback reevaluation',groups=out),indent=2)+'\n');print(out)
