"""Unconditioned fixed grid scanner with frozen greedy-derived predictor history."""
import collections,json,sys,time,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1329_native_tdt'));from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1330_tdt_prefix'));from lattice import token_path,exact_mass,logsoftmax
J=lambda p:json.load(open(p))
def starts(n,k):
 if n<k:return []
 return sorted(set(range(0,n-k+1,2))|{n-k})
def text(ids,tokens):return ''.join(tokens[i]for i in ids).replace('▁',' ').strip()
def loc(a,b,interval):
    lo,hi=interval;start,end=1280*a,1280*b;c=(start+end)/2
    return bool(lo-1280<=c<=hi+1280 and min(end,hi)>max(start,lo))
def main(split):
 if split not in ('CAL','CHECK'):raise ValueError('split')
 proto=sha(P/'protocol.json')
 if split=='CHECK':
  gate=J(P/'frozen-cal.json');assert gate['protocol_sha']==proto and gate['cal_receipt_sha']==sha(P/'CAL-receipt.json')
 D=J(P/'design.json');B=J(P/(split+'-board.json'));assert sha(P/(split+'-audio.npz'))==B['archive_sha'];z=np.load(P/(split+'-audio.npz'))
 qs=sorted(w for f in D['families']if f['split']==split and f['family']<8 for w in f['words']);assert len(qs)==8
 m=NativeTDT(3);paths={q:token_path(q,m.tokens,m.blank)for q in qs};zero=np.zeros((2,1,640),np.float32)
 rows=[];features={};calls=0;windows=0;t0=time.monotonic();dp_count=0
 for r in B['rows']:
  x=z[r['key']];assert H(x)==r['pcm_sha'];h,meta=m.encode(x);features[r['key']]=h
  free=m.decode(h);ids=free['token_ids'];frames=free['frame_indices'];assert len(ids)==len(frames);calls+=free['joiner_calls']
  d,s=m._dec(m.blank,(zero,zero.copy()));state=[(d,s)]
  for tok in ids:d,s=m._dec(tok,s);state.append((d,s))
  preds={};jcache={};top={arm:{}for arm in ('empty_only','competition')};records=[]
  def pred(p,path):
   k=p,tuple(path)
   if k not in preds:
    d,s=state[p];a=[d]
    for tok in path:d,s=m._dec(tok,s);a.append(d)
    preds[k]=a
   return preds[k]
  def mass(a,b,p,path):
   nonlocal calls,dp_count
   ds=pred(p,path);columns=[]
   for d in ds:
    k=H(d);col=[]
    for t in range(a,b):
     key=(k,t)
     if key not in jcache:
      raw=m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);jcache[key]=(logsoftmax(raw[:1025]),logsoftmax(raw[1025:]));calls+=1
     col.append(jcache[key])
    columns.append(col)
   tl=np.stack([np.stack([x[0]for x in c])for c in columns],axis=1);dl=np.stack([np.stack([x[1]for x in c])for c in columns],axis=1)
   dp_count+=1
   return exact_mass(tl,dl,path,m.blank,tuple(range(5)))
  for k in (4,6,8):
   for a in starts(len(h),k):
    b=a+k;windows+=1;p=sum(j<a for j in frames);g=tuple(tok for tok,t in zip(ids,frames)if a<=t<b)
    masses={q:mass(a,b,p,path)for q,path in paths.items()};empty=mass(a,b,p,());free_mass=empty if not g else mass(a,b,p,g);free_text=text(g,m.tokens)
    for q,v in masses.items():
     denom=max([empty]+[x for w,x in masses.items()if w!=q]+([free_mass]if g and free_text!=q else []))
     for arm,score in [('empty_only',v-empty),('competition',v-denom)]:
      c=top[arm].get(q)
      if c is None or score>c['score']:top[arm][q]=dict(score=score,window=[a,b],mass=v,empty=empty,free_mass=free_mass,free_text=free_text)
    records.append(dict(window=[a,b],prefix_tokens=p,free_ids=list(g),free_mass=free_mass,empty=empty,masses=masses))
  if any(not np.isfinite(x['score'])for d in top.values()for x in d.values()):raise ValueError('nonfinite score')
  # Greedy open text word spans using token starts, preserving repeated query behavior.
  spans=[];cur=[];st=0;ed=0
  for tok,t,du in zip(ids,frames,free['durations']):
   piece=m.tokens[tok]
   if piece.startswith('▁')and cur:
    spans.append((text(cur,m.tokens),st,ed));cur=[]
   if not cur:st=t
   cur.append(tok);ed=max(t+max(1,du),st+1)
  if cur:spans.append((text(cur,m.tokens),st,ed))
  greedy=[dict(q=w,window=[a,b])for w,a,b in spans if w in qs]
  rows.append(dict(key=r['key'],family=r['family'],condition=r['condition'],kind=r['kind'],body=r['body'],root=r['root'],source=r['source'],carrier=r['carrier'],role=r['role'],body_interval=r['body_interval'],pcm_sha=r['pcm_sha'],**meta,top=top,greedy=greedy,free=free,grid=records))
  if len(rows)%12==0:print(split,len(rows),'windows',windows,'joiner',calls,'DP',dp_count,'seconds',round(time.monotonic()-t0,1),flush=True)
 f=P/(split+'-encoded.npz');np.savez_compressed(f,**features)
 (P/(split+'-receipt.json')).write_text(json.dumps(dict(split=split,protocol_sha=proto,board_sha=sha(P/(split+'-board.json')),encoded_sha=sha(f),actual_encoders=len(rows),joiner_calls=calls,windows=windows,exact_dp=dp_count,paths={q:list(p)for q,p in paths.items()},rows=rows),indent=2,allow_nan=False)+'\n')
 print(split,'complete',len(rows),calls,windows,dp_count,flush=True)
if __name__=='__main__':main(sys.argv[1])
