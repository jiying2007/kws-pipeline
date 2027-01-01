"""Same physical pair spans and candidate sequences, no runtime oracle claim."""
import collections
import numpy as np
def build(rows):
 g=collections.defaultdict(list)
 for r in rows:g[r['group'],r['onset'],r['condition']].append(r)
 for key,rr in sorted(g.items()):
  rr=sorted(rr,key=lambda r:r['role']);assert len(rr)==2 and [r['role']for r in rr]==[0,1];N=rr[0]['physical_release'];assert all(r['physical_release']==N for r in rr)
  assert rr[0]['words'][:rr[0]['body_index']]==rr[1]['words'][:rr[1]['body_index']]
  spans={}
  for kind,field,margin in [('local','body_interval',320),('full','two_interval',1280)]:
   spans[kind]=[max(0,min(r[field][0]for r in rr)-margin),min(N,max(r[field][1]for r in rr)+margin)]
  cand={}
  for kind in ('local','full'):
   cand[kind]=[]
   for r in rr:
    n=r['body_index'];k=1 if kind=='local'else 2
    cand[kind].append(dict(text=' '.join(r['words'][n:n+k]),phones=sum(r['parts'][n:n+k],[])))
  assert (cand['full'][0]['phones']==cand['full'][1]['phones'])==(rr[0]['kind']=='juncture')
  yield key,rr,spans,cand
