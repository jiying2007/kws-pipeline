"""Fail closed on frozen new CHECK, complete train scope and real update receipts."""
from pathlib import Path
import json,collections,hashlib
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage';J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 d=J(P/'manifest.json');tr=J(P/'feature-receipt.json');S=J(P/'schedule.json');rows={(r['pair'],r['condition'],r['role']):r for r in d['rows']if r['split']=='TRAIN'};rc={(r['pair'],r['condition'],r['role']):r for r in tr['rows']}
 if set(rows)!=set(rc)or len(rc)!=2052 or any(rows[k]['pcm_sha']!=rc[k]['pcm_sha']for k in rows):raise ValueError('feature scope')
 roots={k[0]:r['root']for k,r in rows.items()};counts=collections.Counter()
 for b in S:
  if len(b)!=8 or collections.Counter(roots[p]for p,c in b)!={'piper':4,'kitten':4}:raise ValueError('root schedule')
  for p,c in b:
   for role in (0,1):
    counts['examples']+=1;counts['valid_frames']+=rc[p,c,role]['valid_frames'];counts['critical_local_terms']+=int(rc[p,c,role]['critical_frames']>0)
   counts['pairs']+=1
 for a in ('scratch_dense','warm_dense','warm_pair'):
  f=J(P/(a+'-fit.json'));m=P/(a+'-model.pt')
  if f['manifest_sha']!=sha(P/'manifest.json')or f['schedule_sha']!=sha(P/'schedule.json')or f['feature_sha']!=sha(P/'feature-receipt.json')or f['sha']!=sha(m)or f['counts']!=counts or f['updates']!=768:raise ValueError('model evidence')
 if min(tr['class_mass'])<=0:raise ValueError('missing supervised class')
 old=J(D/'selection.json');new=J(P/'check-selection.json');p=[q for f in old['train']+[z for vs in old['held'].values()for z in vs]for q in f['phones']];h=[q for f in new['families']for q in f['phones']];norm=lambda q:tuple(x.rstrip('012')for x in q)
 if set(map(norm,p))&set(map(norm,h)):raise ValueError('query overlap')
 print('PASS',len(rows),'train views',len(roots),'pairs',len(S),'updates per arm',dict(counts),'new CHECK critical inventory',len(new['critical_counts']),flush=True)
if __name__=='__main__':main()
