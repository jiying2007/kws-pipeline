import json,collections,hashlib,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';sys.path.insert(0,str(R));from metrics import words
J=lambda p:json.load(open(p));H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
d=J(P/'receipt.json');board={r['key']:r for r in J(R/'board.json')['rows']};z=np.load(R/'audio.npz');g=collections.defaultdict(list)
full={r['key']:r for r in J(R/'tdt-receipt.json')['rows']};out=[]
for r in d['rows']:
 k=r['key'];assert board[k]['pcm_sha']==r['pcm_sha'] and H(z[k][:r['release']])==r['prefix_sha'];p=words(r['decoded']);hit=p.count(r['body'])==1 and r['foil']not in p;foil=p.count(r['foil'])==1 and r['body']not in p
 g[k].append(dict(r,hit=hit,foil_detected=foil))
for k,rr in g.items():
 rr=sorted(rr,key=lambda x:x['release']);r=rr[0];fullhit=full[k]['unique_body'];eligible=[x for x in rr if not x['pre']];hits=[x for x in eligible if x['hit']];stable=[x for j,x in enumerate(eligible)if x['hit']and all(y['hit']for y in eligible[j:])and fullhit]
 first=hits[0]['release']-r['body_end']if hits else None;st=stable[0]['release']-r['body_end']if stable else None
 out.append(dict(key=k,pair=r['pair'],root=r['root'],role=r['role'],condition=r['condition'],pre_any=rr[0]['hit']or rr[0]['foil_detected'],first_ms=None if first is None else first/16,stable_ms=None if st is None else st/16,fullhit=fullhit,by500=any(x['hit']and 0<=x['release']-r['body_end']<=8000 for x in eligible),stable_by500=st is not None and 0<=st<=8000,foil_seen=any(x['foil_detected']for x in eligible),revisions=sum(a['hit']!=b['hit']for a,b in zip(eligible,eligible[1:])),rungs=len(eligible)))
agg={}
for root in ('all','kitten','piper'):
 for c in ('clean','5dB'):
  q=[r for r in out if r['condition']==c and(root=='all'or r['root']==root)];pairs=collections.defaultdict(list)
  for r in q:pairs[r['pair']].append(r)
  assert all(len(p)==2 for p in pairs.values())
  keys=('fullhit','pre_any','by500','stable_by500','foil_seen')
  agg[root+'|'+c]=dict(n=len(q),pairs=len(pairs),counts={k:sum(r[k]for r in q)for k in keys},complete={k:sum(all(r[k]for r in p)for p in pairs.values())for k in keys},first_ms=[r['first_ms']for r in q],stable_ms=[r['stable_ms']for r in q],revisions=sum(r['revisions']for r in q))
res=dict(base='8758df3db839df476c5c6aa95ba1419a27933cf5',actual=d['actual_examples'],source_rows=len(out),aggregate=agg,scope=d['scope'],span_sensitivity=J(P/'span-sensitivity.json'),phone_noisy_mask_status='NOT_RUN (phone evaluated original noisy and clean edited only)')
(P/'result.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps(agg,indent=2))
