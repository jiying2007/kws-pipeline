"""No new inference/training. Same V1337 TIMIT frozen posteriors and pair-shared spans."""
import json,hashlib,collections,sys,time
from pathlib import Path
import numpy as np
from ordered import ordered,position_odds,substring_mass
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1337_joint_word';sys.path.insert(0,str(R/'v1277_joint'));from timit_contract import phones,CLOSURE
def J(p):return json.loads(p.read_text())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def H(x):return hashlib.sha256(x.tobytes()).hexdigest()
def main():
 data=J(V/'board.json');rec=J(V/'timit-receipt.json');assert sha(V/'timit-post.npz')==rec['archive_sha'];Z=np.load(V/'timit-post.npz');v=J(R/'v1277_joint/timit/vocab.json');F=J(V/'design.json')['families'];labels=[(f['family'],j,tuple(v[p]for p in phones(f['phones'][j])))for f in F for j in (0,1)];assert len(labels)==12 and len(set(x[2]for x in labels))==12
 rows={r['key']:r for r in data['rows']};ignore=tuple(v[x]for x in CLOSURE.values());out=[];t0=time.monotonic()
 for j,r in enumerate(rec['rows']):
  r0=rows[r['key']];z=Z[r['key']];assert H(z)==r['posterior_sha']and r['pcm_sha']==r0['pcm_sha'];cent=200+320*np.arange(len(z))
  # Fixed pair-shared local and full spans, no row-specific fitting.
  for span in ('local','full','prefix'):
   a,b=r['spans']['local' if span=='prefix' else span]
   if span=='prefix':a,b=max(0,a-(b-a)),a
   q=z[(cent>=a)&(cent<b)]
   if len(q)<max(len(x[2]) for x in labels):
    if span!='prefix':raise ValueError('short body span')
    out.append(dict(key=r['key'],group=r['group'],family=r['family'],role=r['role'],onset=r['onset'],condition=r['condition'],span=span,frames=len(q),missing=True));continue
   p=np.exp(q.astype(float));p/=p.sum(1,keepdims=True);log=np.log(np.maximum(p,1e-300));scores=[]
   for fi,ro,ids in labels:
    x=position_odds(log,ids);ind=float(np.sort(x.max(1)).mean());o,w,path=ordered(x);h,m=substring_mass(p,ids,v['[PAD]'],ignore)
    scores.append(dict(family=fi,role=ro,ind=ind,ordered=o,weak=w,hit_probability=h,other_probability=m,slots=path))
   ids=labels[2*r['family']+r['role']][2];variant=list(reversed(ids));rev=None
   if tuple(variant)!=ids:
    x=position_odds(log,variant);o,w,path=ordered(x);rev=dict(ind=float(np.sort(x.max(1)).mean()),ordered=o,weak=w,hit_probability=substring_mass(p,variant,v['[PAD]'],ignore)[0])
   out.append(dict(key=r['key'],group=r['group'],family=r['family'],role=r['role'],onset=r['onset'],condition=r['condition'],span=span,frames=len(q),scores=scores,reverse=rev))
  if (j+1)%32==0:print(j+1,round(time.monotonic()-t0,2),flush=True)
 def agg(rr):
  out={}
  for method in ('ind','ordered','hit_probability'):
   result=collections.Counter()
   for r in rr:
    i=2*r['family']+r['role'];s=r['scores'];val=s[i][method];thr=.5 if method=='hit_probability'else 0
    result['rows']+=1;result['top_unique']+=int(all(val>x[method]+1e-10 for j,x in enumerate(s)if j!=i));result['pair_rank']+=int(val>s[i^1][method]+1e-10);result['absolute_correct']+=int(val>thr);result['absolute_sibling']+=int(s[i^1][method]>thr);result['absolute_unrelated']+=sum(x[method]>thr for j,x in enumerate(s)if j not in(i,i^1))
    if method=='ordered':
     result['weak_guard_correct']+=int(val>0 and s[i]['weak']>0);result['weak_guard_sibling']+=int(s[i^1][method]>0 and s[i^1]['weak']>0);result['weak_guard_unrelated']+=sum(x[method]>0 and x['weak']>0 for j,x in enumerate(s)if j not in(i,i^1))
    if r['reverse']:
     result['reverse_cases']+=1;result['reverse_rank']+=int(val>r['reverse'][method]+1e-10);result['reverse_absolute']+=int(r['reverse'][method]>thr)
   out[method]=dict(result)
  return out
 agg0={f'{span}|{cond}':agg([r for r in out if r['span']==span and r['condition']==cond])for span in ('local','full')for cond in ('clean','white5')}
 prefix={}
 for cond in ('clean','white5'):
  rr=[r for r in out if r['span']=='prefix' and r['condition']==cond];good=[r for r in rr if not r.get('missing')]
  prefix[cond]=dict(total=len(rr),available=len(good),ind=sum(x['ind']>0 for r in good for x in r['scores']),ordered=sum(x['ordered']>0 for r in good for x in r['scores']),weak=sum(x['ordered']>0 and x['weak']>0 for r in good for x in r['scores']),substring=sum(x['hit_probability']>.5 for r in good for x in r['scores']))
 (P/'receipt.json').write_text(json.dumps(dict(rows=out,source_timit_sha=sha(V/'timit-receipt.json'),source_archive_sha=sha(V/'timit-post.npz')),separators=(',',':'))+'\n')
 (P/'aggregate.json').write_text(json.dumps(dict(result=agg0,prefix_negative=prefix,rows=len(out),query_paths=sum(len(r.get('scores',[])) for r in out),source_receipt_sha=sha(V/'timit-receipt.json'),scope='Old exposed offline TIMIT posteriors only. Exact substring partition after collapsing CTC then removing stop closures, no lexical boundary or runtime assertion. Thresholds zero local odds, or 0.5 substring probability, not calibrated.'),indent=2)+'\n');print(json.dumps(agg0,indent=2))
if __name__=='__main__':main()
