"""Frozen clip-level CAL thresholds. No product FAR/FRR or per-window tuning."""
import collections,json,hashlib,math,sys
from pathlib import Path
P=Path(__file__).resolve().parent
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
GRID=(-12,-10,-8,-6,-4,-2,0,2,4,6,8,10,12,16,20,24,None)
def located(w,interval):
 a,b=w;lo,hi=interval;start,end=1280*a,1280*b;c=(start+end)/2
 return bool(lo-1280<=c<=hi+1280 and min(end,hi)>max(start,lo))
def event(r,arm,th):
 if arm=='greedy':
  hits=r['greedy'];q=hits[0]['q']if len(hits)==1 else None;w=hits[0]['window']if q is not None else None
 else:
  q,v=min(r['top'][arm].items(),key=lambda kv:(-kv[1]['score'],kv[0]));w=v['window']
  if th is None or v['score']<th:q=None;w=None
 if q is None:return 'miss'if r['kind']=='pos'else'reject'
 if r['kind']!='pos':return 'false'
 if q!=r['body']:return 'wrong'
 if not located(w,r['body_interval']):return 'mislocated'
 return 'hit'
def counts(rr,arm,th):
 C=collections.Counter(event(r,arm,th)for r in rr);n=sum(r['kind']=='pos'for r in rr);neg=len(rr)-n
 return dict(n_pos=n,n_neg=neg,hit=C['hit'],wrong=C['wrong'],mislocated=C['mislocated'],miss=C['miss'],false=C['false'],reject=C['reject'])
def fit(rr,arm):
 vals=[]
 for th in GRID:
  x=counts(rr,arm,th);vals.append(dict(threshold=th,**x))
 good=[x for x in vals if x['false']==0 and x['wrong']+x['mislocated']<=math.floor(.05*x['n_pos'])]
 best=max(good,key=lambda x:(x['hit'],float('inf')if x['threshold']is None else x['threshold']))
 return best,vals
def report(rr,arm,th):
 groups=collections.defaultdict(list)
 for r in rr:
  for k in ('all',r['condition'],r['root'],'family'+str(r['family'])):groups[k].append(r)
 return {k:counts(v,arm,th)for k,v in groups.items()}
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='freeze':
  D=J(P/'CAL-receipt.json');assert D['protocol_sha']==sha(P/'protocol.json');rr=D['rows'];assert len(rr)==144
  frozen={};curves={}
  for arm in ('empty_only','competition'):
   best,curve=fit(rr,arm);frozen[arm]=best;curves[arm]=curve
  (P/'frozen-cal.json').write_text(json.dumps(dict(protocol_sha=D['protocol_sha'],cal_receipt_sha=sha(P/'CAL-receipt.json'),arms=frozen,curves=curves),indent=2)+'\n')
  print(frozen,flush=True)
 elif mode=='report':
  F=J(P/'frozen-cal.json');assert F['protocol_sha']==sha(P/'protocol.json')and F['cal_receipt_sha']==sha(P/'CAL-receipt.json')
  out={}
  for split in ('CAL','CHECK'):
   D=J(P/(split+'-receipt.json'));assert D['protocol_sha']==F['protocol_sha'];rr=D['rows'];assert len(rr)==144
   out[split]=dict(actual_encoders=D['actual_encoders'],joiner_calls=D['joiner_calls'],windows=D['windows'],exact_dp=D['exact_dp'],metrics={arm:report(rr,arm,F['arms'][arm]['threshold']if arm!='greedy'else None)for arm in ('empty_only','competition','greedy')})
   for arm,m in out[split]['metrics'].items():print(split,arm,[(k,m[k])for k in ('all','clean','white5','protected0')])
  (P/'aggregate.json').write_text(json.dumps(dict(scope='Fresh-family/voice split, ordinary single-utterance winner; closed finite candidate alternative plus unconstrained greedy substring; no full open posterior or event FAR.',frozen=F['arms'],cal_receipt_sha=F['cal_receipt_sha'],protocol_sha=F['protocol_sha'],splits=out),indent=2)+'\n')
 else:raise ValueError(mode)
