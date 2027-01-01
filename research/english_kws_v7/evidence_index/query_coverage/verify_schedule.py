"""Verify actual TRAIN scope, 39 positive embedding exposures, distinct negatives and fixed budgets."""
from pathlib import Path
import json,hashlib,collections,sys
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from train_grid import complete,contains
from train import ids
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 d=J(P/'manifest.json');t=J(P/'hidden-receipt.json');S=J(P/'schedule.json');D=collections.defaultdict(dict)
 for r in d['rows']:
  if r['admitted_train']:D[r['pair']][r['condition'],r['role']]=r
 h={(r['pair'],r['condition'],r['role']):r for r in t['rows']}
 if len(h)!=len(t['rows']) or len(h)!=len(D)*4:raise ValueError('hidden count')
 for p,rr in D.items():
  for (c,role),r in rr.items():
   if r['split']!='TRAIN'or h[p,c,role]['pcm_sha']!=r['pcm_sha']:raise ValueError('scope')
 ex=collections.Counter();grid_sizes=collections.Counter()
 for batch in S:
  if len(batch)!=8 or collections.Counter(D[p]['clean',0]['root']for p,*_ in batch)!={'piper':4,'kitten':4}:raise ValueError('balanced schedule')
  for p,c,n,o,es in batch:
   q=[ids(x)for x in D[p]['clean',0]['qs']]
   if D[n]['clean',0]['family']==D[p]['clean',0]['family']:raise ValueError('same family negative')
   for role in (0,1):
    x=complete(D[n]['clean',0],role);y=complete(D[p]['clean',0],role)
    if any(contains(x,v)for v in q)or contains(y,tuple(o)):raise ValueError('canonical negative target appears')
    for j,k in enumerate(es[role]):
     if k<max(8,max(map(len,q)))or k>D[n][c,role]['samples']//160+1:raise ValueError('window')
     grid_sizes[k]+=1
   for v in q:ex.update(v)
 if len(ex)!=39:raise ValueError('positive phone coverage')
 for arm in ('endpoint','grid'):
  f=J(P/(arm+'-fit.json'))
  if f['updates']!=len(S)or f['counts']['pairs']!=len(S)*8 or f['counts']['nonintent']!=len(S)*8*4 or f['counts']['other_query']!=len(S)*8*2 or f['head_sha']!=sha(P/(arm+'-head.pt'))or f['manifest_sha']!=sha(P/'manifest.json')or f['schedule_sha']!=sha(P/'schedule.json')or f['hidden_sha']!=sha(P/'hidden-receipt.json'):raise ValueError('fit')
 print('actual TRAIN',len(D),'pairs',len(h),'features: schedule',len(S),'steps, positive phone counts min/max',min(ex.values()),max(ex.values()),'grid distinct endpoints',len(grid_sizes),flush=True)
if __name__=='__main__':main()
