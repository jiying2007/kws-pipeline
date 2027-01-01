"""Same-span symmetric lexical lattice, native free output separate."""
import json,sys,time,itertools,collections
from pathlib import Path
import numpy as np
from pairs import build
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1329_native_tdt'));from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1330_tdt_prefix'));from lattice import token_path,logsoftmax
sys.path.insert(0,str(R/'v1332_all_segmentations'));from segmentation import enumerate_paths,whole_spans;from fast import mass
J=lambda p:json.load(open(p))
def main():
 D=J(P/'board.json');f=P/'audio.npz';assert sha(f)==D['archive_sha'];A=np.load(f);m=NativeTDT(2);zero=np.zeros((2,1,640),np.float32);d,s=m._dec(m.blank,(zero,zero.copy()));states={(): (d,s)};out=[];cache={};n=0;calls=0;dp=0;st=time.monotonic()
 def state(hist):
  if hist not in states:
   d,s=state(hist[:-1]);states[hist]=m._dec(hist[-1],s)
  return states[hist]
 def paths(text):
  v=[]
  for word in text.split():
   pp=enumerate_paths(word,m.tokens,m.blank);v.append([p for p in pp if len(p)==len(pp[0])])
  return sorted(set(sum(x,())for x in itertools.product(*v)))
 for key,rr,sp,cand in build([r for r in D['rows']if r['condition']=='clean']):
  h={}
  for r in rr:
   x=A[r['key']];assert H(x)==r['pcm_sha'];h[r['key']],_=m.encode(x);cache[r['key']]=h[r['key']];n+=1
  mn=min(len(v)for v in h.values());pre=tuple(token_path(' '.join(rr[0]['words'][:rr[0]['body_index']]),m.tokens,m.blank))
  for r in rr:
   enc=h[r['key']];free=m.decode(enc);calls+=free['joiner_calls'];words=[x['surface']for x in whole_spans(free['token_ids'],free['frame_indices'],free['durations'],m.tokens)if x['left']and x['right']]
   jc={};outscore={}
   def pn(a,b,path):
    nonlocal calls,dp
    T=b-a;U=len(path)+1;bl=np.empty((T,U));la=np.zeros((T,U));du=np.empty((T,U,5))
    for u in range(U):
     hist=pre+path[:u];d,s=state(hist)
     for j,t in enumerate(range(a,b)):
      k=hist,t
      if k not in jc:
       x=m.j.run(None,dict(encoder_outputs=enc[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);jc[k]=(logsoftmax(x[:1025]),logsoftmax(x[1025:]));calls+=1
      l,dl=jc[k];bl[j,u]=l[m.blank];du[j,u]=dl
      if u<U-1:la[j,u]=l[path[u]]
    dp+=1;return mass(bl,la,du)
   for kind in ('local','full'):
    a,b=sp[kind];l=max(0,a//1280);u=min(mn,(b+1279)//1280);assert u>l
    ps=[paths(c['text'])for c in cand[kind]];val=[max(pn(l,u,p)for p in pp)for pp in ps]
    outscore[kind]=dict(logmass=[v if np.isfinite(v)else None for v in val],margin=val[0]-val[1]if all(np.isfinite(v)for v in val)else None,window=[l,u],paths=[len(p)for p in ps])
   own=cand['full'][r['role']]['text'].split();foil=cand['full'][1-r['role']]['text'].split()
   def matches(w):return sum(words[i:i+len(w)]==w for i in range(len(words)-len(w)+1))
   out.append(dict(key=r['key'],group=r['group'],family=r['family'],kind=r['kind'],onset=r['onset'],condition=r['condition'],root=r['root'],carrier=r['carrier'],role=r['role'],pcm_sha=r['pcm_sha'],encoded_sha=H(enc),spans=sp,scores=outscore,free_correct=matches(own)==1 and matches(foil)==0,free=free))
  if n%16==0:print(n,calls,dp,round(time.monotonic()-st,1),flush=True)
 f=P/'tdt-encoded.npz';np.savez_compressed(f,**cache);(P/'tdt-receipt.json').write_text(json.dumps(dict(actual_encoders=n,joiner_calls=calls,exact_paths=dp,archive_sha=sha(f),rows=out),indent=2,allow_nan=False)+'\n');print('complete',n,calls,dp,flush=True)
if __name__=='__main__':main()
