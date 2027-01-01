"""Unconditioned fixed grid scanner with frozen greedy-derived predictor history."""
import collections,json,sys,time,hashlib,subprocess,os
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
def main(split,part=None,parts=1):
 if split not in ('CAL','CHECK'):raise ValueError('split')
 proto=sha(P/'protocol.json')
 if split=='CHECK':
  gate=J(P/'frozen-cal.json');assert gate['protocol_sha']==proto and gate['cal_receipt_sha']==sha(P/'CAL-receipt.json')
 D=J(P/'design.json');B=J(P/(split+'-board.json'));assert sha(P/(split+'-audio.npz'))==B['archive_sha'];z=np.load(P/(split+'-audio.npz'))
 qs=sorted(w for f in D['families']if f['split']==split and f['family']<8 for w in f['words']);assert len(qs)==8
 m=NativeTDT(3);paths={q:token_path(q,m.tokens,m.blank)for q in qs};zero=np.zeros((2,1,640),np.float32)
 rows=[];features={};calls=0;windows=0;t0=time.monotonic();dp_count=0
 selected=B['rows'] if part is None else B['rows'][part::parts]
 suffix=split if part is None else split+'-part'+str(part)
 for r in selected:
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
  if len(rows)%12==0:print(suffix,len(rows),'windows',windows,'joiner',calls,'DP',dp_count,'seconds',round(time.monotonic()-t0,1),flush=True)
 f=P/(suffix+'-encoded.npz');np.savez_compressed(f,**features)
 (P/(suffix+'-receipt.json')).write_text(json.dumps(dict(split=split,protocol_sha=proto,board_sha=sha(P/(split+'-board.json')),encoded_sha=sha(f),actual_encoders=len(rows),joiner_calls=calls,windows=windows,exact_dp=dp_count,paths={q:list(p)for q,p in paths.items()},rows=rows),indent=2,allow_nan=False)+'\n')
 print(suffix,'complete',len(rows),calls,windows,dp_count,flush=True)
def sharded_check(parts=3):
 # Execution-only acceleration; each worker uses identical per-clip inputs,
 # algorithm, and frozen CAL gate, no threshold fitting or shared model state.
 gate=J(P/'frozen-cal.json');assert gate['protocol_sha']==sha(P/'protocol.json') and gate['cal_receipt_sha']==sha(P/'CAL-receipt.json')
 procs=[]
 for i in range(parts):
  f=(P/('CHECK-part'+str(i)+'.log')).open('w')
  procs.append((subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'CHECK',str(i),str(parts)],stdout=f,stderr=subprocess.STDOUT),f))
 for p,f in procs:
  rc=p.wait();f.close()
  if rc:raise RuntimeError('CHECK shard '+str(rc))
 B=J(P/'CHECK-board.json');rows={};features={};ds=[]
 for i in range(parts):
  suffix='CHECK-part'+str(i);d=J(P/(suffix+'-receipt.json'));z=P/(suffix+'-encoded.npz');assert d['protocol_sha']==gate['protocol_sha'] and d['board_sha']==sha(P/'CHECK-board.json') and d['encoded_sha']==sha(z)
  assert [r['key']for r in d['rows']]==[r['key']for r in B['rows'][i::parts]]
  with np.load(z)as f:
   for r in d['rows']:
    k=r['key'];h=f[k];assert k not in rows and H(h)==r['encoded_sha'];rows[k]=r;features[k]=h
  ds.append(d)
 ordered=[r['key']for r in B['rows']];assert len(ordered)==len(rows)==144
 assert all(d['paths']==ds[0]['paths']for d in ds)
 f=P/'CHECK-encoded.npz';np.savez_compressed(f,**{k:features[k]for k in ordered})
 D={k:ds[0][k]for k in ('split','protocol_sha','board_sha','paths')};D.update(encoded_sha=sha(f),actual_encoders=len(rows),joiner_calls=sum(d['joiner_calls']for d in ds),windows=sum(d['windows']for d in ds),exact_dp=sum(d['exact_dp']for d in ds),rows=[rows[k]for k in ordered])
 (P/'CHECK-receipt.json').write_text(json.dumps(D,indent=2,allow_nan=False)+'\n');print('CHECK complete',D['actual_encoders'],D['joiner_calls'],D['windows'],D['exact_dp'],flush=True)
if __name__=='__main__':
 if len(sys.argv)==4:main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
 elif sys.argv[1]=='CHECK':sharded_check()
 else:main(sys.argv[1])
