"""Pair rank and same-onset attribution; juncture identical phone paths not negatives."""
import json,collections,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda v:hashlib.sha256(v.tobytes()).hexdigest()
def main():
 B=J(P/'board.json');audio=P/'audio.npz';assert sha(audio)==B['archive_sha'];A=np.load(audio);m={r['key']:r for r in B['rows']};out={};allpairs={}
 for model,cachefile,hashfield in [('timit','timit-post.npz','posterior_sha'),('tdt','tdt-encoded.npz','encoded_sha')]:
  D=J(P/(model+'-receipt.json'));f=P/cachefile;assert sha(f)==D['archive_sha'];z=np.load(f);g=collections.defaultdict(list)
  for r in D['rows']:
   v=m[r['key']];assert r['pcm_sha']==v['pcm_sha']==H(A[r['key']])and H(z[r['key']])==r[hashfield];g[r['group'],r['onset'],r['condition']].append(r)
  assert len(D['rows'])==224 and len(g)==112
  G=collections.defaultdict(list);pairs={}
  for k,rr in g.items():
   rr=sorted(rr,key=lambda r:r['role']);a,b=rr;assert [r['role']for r in rr]==[0,1]
   r=dict(key=str(k),family=a['family'],kind=a['kind'],onset=a['onset'],condition=a['condition'],root=a['root'],carrier=a['carrier'],arms={w:[v['scores'][w]['margin']for v in rr]for w in ('local','full')})
   if model=='tdt':r['free']=[v['free_correct']for v in rr]
   pairs[k]=r
   for key in ('all',r['root'],'family'+str(r['family']),'carrier'+str(r['carrier'])):G[r['kind'],r['condition'],str(r['onset']),key].append(r)
  allpairs[model]=pairs
  def calc(rr,w):
   v=[r['arms'][w]for r in rr if all(x is not None for x in r['arms'][w])]
   if not v:return dict(n=len(rr),valid=0)
   if model=='timit'and rr[0]['kind']=='juncture'and w=='full':
    assert all(a==b==0 for a,b in v);return dict(n=len(rr),valid=len(v),identical_chain_zero_margin=len(v),ambiguous_not_scored=True)
   return dict(n=len(rr),valid=len(v),base_correct=sum(a>0 for a,b in v),extension_correct=sum(b<0 for a,b in v),complete=sum(a>0 and b<0 for a,b in v),pair_rank=sum(a>b for a,b in v),median_delta=float(np.median([a-b for a,b in v])),median_center=float(np.median([(a+b)/2 for a,b in v])))
  groups={}
  for k,rr in G.items():
   o={w:calc(rr,w)for w in ('local','full')}
   if rr[0]['kind']=='extension':
    v=[r for r in rr if all(x is not None for w in ('local','full')for x in r['arms'][w])]
    o['attribution']=dict(valid=len(v),local_base_false=sum(r['arms']['local'][0]<0 for r in v),full_base_false=sum(r['arms']['full'][0]<0 for r in v),local_false_full_correct=sum(r['arms']['local'][0]<0 and r['arms']['full'][0]>0 for r in v),local_correct_full_false=sum(r['arms']['local'][0]>0 and r['arms']['full'][0]<0 for r in v))
   if model=='tdt':o['free']=dict(n=len(rr),base_correct=sum(r['free'][0]for r in rr),extension_correct=sum(r['free'][1]for r in rr),complete=sum(all(r['free'])for r in rr))
   groups['|'.join(k)]=o
  out[model]=dict(actual_encoders=D['actual_encoders'],exact_paths=D['exact_paths'],joiner_calls=D.get('joiner_calls',0),metrics=groups)
  for k,v in groups.items():
   if k.endswith('|all'):print(model,k,v,flush=True)
 # matched signs across observers are separate from their individual ranks.
 cross=collections.defaultdict(list)
 for k,a in allpairs['timit'].items():
  b=allpairs['tdt'][k];assert all(a[x]==b[x]for x in ('family','kind','onset','condition','root','carrier'))
  for w in ('local','full'):
   if a['kind']=='juncture'and w=='full':continue
   if all(x is not None for x in a['arms'][w]+b['arms'][w]):
    u,v=a['arms'][w],b['arms'][w];key='|'.join((a['kind'],a['condition'],str(a['onset']),w));cross[key].append(dict(rank_agree=(u[0]>u[1])==(v[0]>v[1]),both_rank=u[0]>u[1]and v[0]>v[1],both_complete=u[0]>0>u[1]and v[0]>0>v[1]))
 out['cross']={k:dict(n=len(v),**{s:sum(x[s]for x in v)for s in ('rank_agree','both_rank','both_complete')})for k,v in cross.items()}
 (P/'aggregate.json').write_text(json.dumps(dict(scope='New crossed synthetic mechanism; same physical local/full spans, fixed known prefix, no runtime gating, identical phone-chain juncture diagnostic only.',models=out),indent=2)+'\n')
if __name__=='__main__':main()
