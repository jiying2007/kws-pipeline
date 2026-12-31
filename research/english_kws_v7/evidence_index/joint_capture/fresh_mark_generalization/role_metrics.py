"""Complete role-pair metrics; never substitute marginal rank for absolute evidence."""
from collections import defaultdict
def paired_metrics(rows):
 grouped=defaultdict(dict)
 for r in rows:
  k=(r['family'],r['source'],r['carrier']);role=r['role']
  if role not in (0,1)or role in grouped[k]:raise ValueError("bad role")
  grouped[k][role]=r
 if any(set(v)!={0,1}for v in grouped.values()):raise ValueError("missing role")
 return dict(n=len(rows),relative=sum(r['relative']>0 for r in rows),absolute=sum(bool(r['absolute_top1'])for r in rows),role={str(i):dict(n=sum(r['role']==i for r in rows),absolute=sum(r['role']==i and bool(r['absolute_top1'])for r in rows))for i in (0,1)},complete_absolute_pairs=sum(all(r['absolute_top1']for r in v.values())for v in grouped.values()),complete_relative_pairs=sum(all(r['relative']>0 for r in v.values())for v in grouped.values()),pairs=len(grouped))
