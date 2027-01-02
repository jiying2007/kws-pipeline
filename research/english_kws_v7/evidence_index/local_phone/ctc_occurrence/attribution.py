"""Reconstruct effective CTC weighting and matched wrong-speech reciprocity."""
import ast,json,collections
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent/'v1373_factorial'
J=lambda p:json.loads(p.read_text())
def weight():
 sched=J(B/'ax-schedule.json');length={}
 for root in ('piper','kitten','flite'):
  for r in J(B/root/'check-manifest.json')['rows']:
   if r['split']=='TRAIN':length[(('v1373_'+root,r['pair']),r['condition'],r['role'])]=len(r['qs'][r['role']])+(10 if r['carrier']==0 else 8)
 out={}
 for f in ('new-feature-receipt.json','ax-feature-receipt.json'):
  receipt={ast.literal_eval(r['key']):r for r in J(B/f)};coeff=collections.Counter();normalized=collections.Counter();draw=collections.Counter();denom=collections.Counter()
  for batch in sched:
   keys=[(tuple(p),c,i)for p in batch for c in ('clean','white5')for i in (0,1)]
   a=[k for k in keys if k in receipt and receipt[k]['ctc']]
   denom[len(a)]+=1
   for k in a:
    rt=receipt[k]['root'];draw[rt]+=1;coeff[rt]+=.2/len(a);normalized[rt]+=.2/(len(a)*length[k])
  out[f]=dict(draws=draw,denominators=denom,ctc_normalized_example_weight=coeff,raw_nll_weight=normalized)
 return out
def reciprocal():
 rows=J(P/'private-rows.json');m={}
 for rt in ('piper','kitten','flite'):
  for r in J(B/rt/'check-manifest.json')['rows']:
   if r['split']!='TRAIN':m[str((rt,r['pcm_key']))]=r
 index={(r['arm'],r['key']):r for r in rows};out=collections.defaultdict(collections.Counter)
 for r in rows:
  x=m[r['key']];k=str((r['root'],x['pcm_key'].rsplit('|',1)[0]+'|'+str(1-x['role'])));s=index[r['arm'],k]
  assert r['q']==s['foil'] and r['foil']==s['q']
  if 'near'not in r or 'max'not in s:continue
  for qual in ('all','both_qualified')if r['qual'] and s['qual']else ('all',):
   c=out['|'.join((r['arm'],r['root'],r['split'],r['condition'],qual))];c['n']+=1
   for i,name in enumerate(('exact','contains')):
    c[name+'_same_query_other_speech']+=r['near'][0][i]>s['max'][1][i]
    c[name+'_both_roles_same_window']+=r['same'][i][0]>r['same'][i][1] and 'same'in s and s['same'][i][0]>s['same'][i][1]
 return out
if __name__=='__main__':
 print(json.dumps(weight(),indent=2));(P/'weight-aggregate.json').write_text(json.dumps(weight(),indent=2)+'\n')
 if (P/'private-rows.json').exists():
  (P/'reciprocal-aggregate.json').write_text(json.dumps(reciprocal(),indent=2)+'\n')
