"""Frozen clip-level guard with separate inflection and unrelated constraints."""
import json,math,collections,sys,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
ARMS=('compact','boundary','suffix','all_suffix');GRID=(-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,16,20,24,None)
def located(w,interval):
 a,b=w;lo,hi=interval;st,en=1280*a,1280*b;c=(st+en)/2
 return lo-1280<=c<=hi+1280 and min(en,hi)>max(st,lo)
def event(r,arm,th):
 if arm=='greedy':
  g=r['greedy'];q=g[0]['q']if len(g)==1 else None;w=g[0]['window']if q else None
 else:
  tab=r['top'][arm];q=None;w=None
  if tab and th is not None:
   q,v=min(tab.items(),key=lambda t:(-t[1]['score'],t[0]));w=v['window']
   if v['score']<th:q=None;w=None
 if q is None:return 'miss'if r['kind']=='pos'else 'reject_'+r['kind']
 if r['kind']!='pos':return 'false_'+r['kind']
 if q!=r['query']:return 'wrong'
 if not located(w,r['body_interval']):return 'mislocated'
 return 'hit'
def counts(rr,arm,th):
 c=collections.Counter(event(r,arm,th)for r in rr);n=collections.Counter(r['kind']for r in rr)
 return dict(n_pos=n['pos'],n_suffix=n['suffix'],n_unrelated=n['unrelated'],**{k:c[k]for k in ('hit','wrong','mislocated','miss','false_suffix','false_unrelated','reject_suffix','reject_unrelated')})
def fit(rr,arm):
 vals=[dict(threshold=t,**counts(rr,arm,t))for t in GRID]
 ok=[x for x in vals if x['false_unrelated']==0 and x['false_suffix']<=math.floor(.05*x['n_suffix']) and x['wrong']+x['mislocated']<=math.floor(.05*x['n_pos'])]
 best=max(ok,key=lambda x:(x['hit'],float('inf')if x['threshold']is None else x['threshold']));return best,vals
def groups(rr,arm,th):
 g=collections.defaultdict(list)
 for r in rr:
  for k in ('all',r['condition'],r['root'],'family'+str(r['family'])):g[k].append(r)
 return {k:counts(v,arm,th)for k,v in g.items()}
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='freeze':
  D=J(P/'CAL-receipt.json');rr=D['rows'];assert len(rr)==80 and D['protocol_sha']==sha(P/'protocol.json')
  f={};curves={}
  for a in ARMS:f[a],curves[a]=fit(rr,a)
  (P/'frozen-cal.json').write_text(json.dumps(dict(protocol_sha=D['protocol_sha'],cal_receipt_sha=sha(P/'CAL-receipt.json'),arms=f,curves=curves),indent=2)+'\n');print(f)
 elif mode=='report':
  F=J(P/'frozen-cal.json');assert F['protocol_sha']==sha(P/'protocol.json')and F['cal_receipt_sha']==sha(P/'CAL-receipt.json')
  out={}
  for s in ('CAL','CHECK'):
   D=J(P/(s+'-receipt.json'));rr=D['rows'];assert D['protocol_sha']==F['protocol_sha'] and len(rr)==80
   res={a:groups(rr,a,F['arms'][a]['threshold']if a!='greedy'else None)for a in (*ARMS,'greedy')};out[s]=dict(n=len(rr),counts=D['counts'],paths={w:len(v)for w,v in D['paths'].items()},metrics=res)
   print(s,{a:v['all']for a,v in res.items()},flush=True)
  (P/'aggregate.json').write_text(json.dumps(dict(scope='Fresh synthetic clip experiment, frozen CAL threshold; not open probability or real FAR, no target training.',protocol_sha=F['protocol_sha'],cal_receipt_sha=F['cal_receipt_sha'],frozen=F['arms'],splits=out),indent=2)+'\n')
 else:raise ValueError(mode)
