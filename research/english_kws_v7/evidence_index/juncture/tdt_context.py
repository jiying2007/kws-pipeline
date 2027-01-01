"""Post-exposure prefix control: actual greedy history or blank, same full lexical parses."""
import json,sys,time,itertools,collections
from pathlib import Path
import numpy as np
from pairs import build
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1329_native_tdt'));from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1330_tdt_prefix'));from lattice import token_path,logsoftmax
sys.path.insert(0,str(R/'v1332_all_segmentations'));from segmentation import enumerate_paths;from fast import mass
J=lambda p:json.load(open(p))
def main():
 D=J(P/'board.json');A=J(P/'tdt-receipt.json');f=P/'tdt-encoded.npz';assert sha(f)==A['archive_sha'];z=np.load(f);old={r['key']:r for r in A['rows']};m=NativeTDT(2);zero=np.zeros((2,1,640),np.float32);d,s=m._dec(m.blank,(zero,zero.copy()));states={(): (d,s)};out=[];calls=0;dp=0;t=time.monotonic()
 def state(hist):
  if hist not in states:
   d,s=state(hist[:-1]);states[hist]=m._dec(hist[-1],s)
  return states[hist]
 def paths(text):
  v=[]
  for word in text.split():
   pp=enumerate_paths(word,m.tokens,m.blank);v.append([x for x in pp if len(x)==len(pp[0])])
  return sorted(set(sum(x,())for x in itertools.product(*v)))
 for key,rr,sp,cand in build(D['rows']):
  for r in rr:
   o=old[r['key']];enc=z[r['key']];assert H(enc)==o['encoded_sha'];l,u=o['scores']['full']['window'];pre=tuple(o['free']['token_ids'][j]for j,t1 in enumerate(o['free']['frame_indices'])if t1<l);jc={}
   def pn(hist,path):
    nonlocal calls,dp
    T=u-l;U=len(path)+1;bl=np.empty((T,U));la=np.zeros((T,U));du=np.empty((T,U,5))
    for k in range(U):
     p=hist+path[:k];d,s=state(p)
     for j,t1 in enumerate(range(l,u)):
      key=p,t1
      if key not in jc:
       x=m.j.run(None,dict(encoder_outputs=enc[t1][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);jc[key]=(logsoftmax(x[:1025]),logsoftmax(x[1025:]));calls+=1
      a,b=jc[key];bl[j,k]=a[m.blank];du[j,k]=b
      if k<U-1:la[j,k]=a[path[k]]
    dp+=1;return mass(bl,la,du)
   pp=[paths(c['text'])for c in cand['full']];scores={'known':o['scores']['full']['margin']}
   for mode,hist in [('free_prefix',pre),('blank',())]:
    val=[max(pn(hist,p)for p in ps)for ps in pp];scores[mode]=val[0]-val[1]if all(np.isfinite(v)for v in val)else None
   out.append(dict(key=r['key'],group=r['group'],family=r['family'],kind=r['kind'],onset=r['onset'],condition=r['condition'],root=r['root'],carrier=r['carrier'],role=r['role'],scores=scores,free_prefix=list(pre)))
  if len(out)%32==0:print(len(out),calls,dp,round(time.monotonic()-t,1),flush=True)
 (P/'tdt-context-receipt.json').write_text(json.dumps(dict(rows=out,joiner_calls=calls,exact_paths=dp),indent=2,allow_nan=False)+'\n');g=collections.defaultdict(list)
 for r in out:g[r['group'],r['condition'],r['onset']].append(r)
 G=collections.defaultdict(list)
 for v in g.values():
  a,b=sorted(v,key=lambda r:r['role'])
  for k in ('all',a['root'],'family'+str(a['family'])):G[a['kind'],a['condition'],str(a['onset']),k].append((a,b))
 result={}
 for k,v in G.items():
  result['|'.join(k)]={}
  for m in ('known','free_prefix','blank'):
   q=[(a['scores'][m],b['scores'][m])for a,b in v if a['scores'][m]is not None and b['scores'][m]is not None];result['|'.join(k)][m]=dict(n=len(v),valid=len(q),base=sum(a>0 for a,b in q),extension=sum(b<0 for a,b in q),complete=sum(a>0>b for a,b in q),pair_rank=sum(a>b for a,b in q),median_delta=float(np.median([a-b for a,b in q]))if q else None)
 (P/'tdt-context-aggregate.json').write_text(json.dumps(dict(scope='Exposed fixed full lexical parse and physical mark windows; prefix-only contrast. Not open recognition or calibration; known following candidate remains privileged.',joiner_calls=calls,exact_paths=dp,metrics=result),indent=2)+'\n');print({k:v for k,v in result.items()if k.endswith('|all')},flush=True)
if __name__=='__main__':main()
