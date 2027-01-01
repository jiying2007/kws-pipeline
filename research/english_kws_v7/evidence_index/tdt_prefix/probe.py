"""No-training crossed predictor-prefix experiment on exposed V1329 cache."""
import collections, json, sys, time
from pathlib import Path
import numpy as np
from lattice import exact_mass,logsoftmax,token_path
P=Path(__file__).resolve().parent;V=P.parent/'v1329_native_tdt';sys.path.insert(0,str(V))
from native import NativeTDT,H,sha
J=lambda p:json.load(open(p))
def main():
 m=NativeTDT(2);manifest=J(V/'manifest.json');receipt=J(V/'tdt-feature-receipt.json');assert sha(V/'manifest.json')==receipt['manifest_sha'] and sha(V/'tdt-features.npz')==receipt['archive_sha']
 rmeta={r['id']:r for r in receipt['rows']};cache=np.load(V/'tdt-features.npz')
 rows=[r for r in manifest['rows'] if r['dataset'].startswith('held')];assert len(rows)==144
 g=collections.defaultdict(list)
 for r in rows:g[r['condition'],r['pair'],r['dataset']].append(r)
 assert len(g)==72
 starts={};zero=np.zeros((2,1,640),np.float32);d,s=m._dec(m.blank,(zero,zero.copy()));starts['blank']=(d,s)
 for pre in ('tell me','now say'):
  d,s=starts['blank']
  for tok in token_path(pre,m.tokens,m.blank):d,s=m._dec(tok,s)
  starts[pre]=(d,s)
 words=sorted({r['body']for r in rows});paths={w:token_path(w,m.tokens,m.blank)for w in words};pred={}
 for pre,(d,s)in starts.items():
  for w,path in paths.items():
   a,b=d,s;outs=[a]
   for tok in path:a,b=m._dec(tok,b);outs.append(a)
   pred[pre,w]=outs
 assert len(words)==12
 calls=0;out=[];t0=time.monotonic()
 for (condition,pair,dataset),rr in sorted(g.items()):
  rr=sorted(rr,key=lambda r:r['role']);assert [r['role']for r in rr]==[0,1]and rr[0]['body']==rr[1]['foil_body']and rr[1]['body']==rr[0]['foil_body']
  hs=[]
  for r in rr:
   h=cache[r['id']];meta=rmeta[r['id']];assert H(h)==meta['encoded_sha']and r['pcm_sha']==meta['pcm_sha'] and len(h)==meta['encoded_frames'];hs.append(h)
  # Frozen pair-union nominal body interval plus one ~80ms grid-cell at each side.
  a=max(0,min(r['body_interval'][0]for r in rr)//1280-1);b=min(min(len(h)for h in hs),(max(r['body_interval'][1]for r in rr)+1279)//1280+1)
  assert b>a
  mat={}
  for r,h in zip(rr,hs):
   for pre in starts:
    # Single-frame, single-predictor joiner calls preserve quantization shape.
    # Reuse initial predictor column across words, no changing context after first token.
    cols={};v={}
    for w in [rr[0]['body'],rr[1]['body']]:
     for u,d in enumerate(pred[pre,w]):
      k=H(d)
      if k not in cols:
       z=[]
       for t in range(a,b):
        z.append(m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1));calls+=1
       cols[k]=np.asarray(z)
     logits=np.stack([cols[H(d)]for d in pred[pre,w]],axis=1);assert logits.shape==(b-a,len(paths[w])+1,1030)
     tl,dl=logsoftmax(logits[:,:,:1025]),logsoftmax(logits[:,:,1025:])
     v[w]={name:exact_mass(tl,dl,paths[w],m.blank,tuple(range(5)),alt)for name,alt in [('final_blank',False),('terminal_label',True)]}
     if 'empty' not in v:v['empty']={name:exact_mass(tl[:,:1],dl[:,:1],[],m.blank,tuple(range(5)),alt)for name,alt in [('final_blank',False),('terminal_label',True)]}
    mat.setdefault(str(r['role']),{})[pre]=v
  out.append(dict(condition=condition,pair=pair,dataset=dataset,root=rr[0]['root'],family=rr[0]['family'],carrier=rr[0]['carrier'],words=[r['body']for r in rr],ids=[r['id']for r in rr],window=[a,b],masses=mat))
  if len(out)%12==0:print('pairs',len(out),'calls',calls,'seconds',round(time.monotonic()-t0,2),flush=True)
 for r in out:
  for a in r['masses'].values():
   for v in a.values():
    for d in v.values():assert all(np.isfinite(x)for x in d.values())
 (P/'receipt.json').write_text(json.dumps(dict(scope="V1329 exposed cache. Nominal paired window; fixed minimum-piece paths, not SentencePiece ground truth. Sigma=0; two terminal conventions; no calibrated open posterior.",base='311d7113595c82a6d61095c045375e8f0d6ec642',cache_sha=receipt['archive_sha'],manifest_sha=receipt['manifest_sha'],joiner_calls=calls,word_paths={w:list(p)for w,p in paths.items()},rows=out),indent=2,allow_nan=False)+'\n')
 print('actual',len(out),calls,round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':main()
