"""Matched base/suffix pairs, common white noise; unrelated paired for noise only."""
import collections,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 g=collections.defaultdict(list);raw={}
 for root in ('piper','kitten'):
  d=J(P/(root+'-renders.json'));f=P/(root+'-renders.npz');assert sha(f)==d['archive_sha'];z=np.load(f)
  for r in d['rows']:
   x=z[r['key']];assert H(x)==r['sha'];raw[r['key']]=x
   key=(r['split'],r['source'],r['family'],r['role'])if r['kind']!='unrelated'else(r['split'],r['source'],8+(r['family']-8)//2,0)
   g[key].append(r)
 rows=[];out={};pairs=[]
 for n,(k,rr) in enumerate(sorted(g.items())):
  rr=sorted(rr,key=lambda r:r['i']);assert len(rr)==2
  N=max(r['samples']for r in rr)+6400;x=[np.pad(raw[r['key']].astype(float),(3200,N-3200-r['samples']))for r in rr];sl=slice(3200,N-3200);sp=[[3200+a for a in r['body_span']]for r in rr]
  rng=np.random.default_rng(np.random.SeedSequence([1333001,n]));white=rng.normal(size=N);power=float(np.mean(np.stack(x)[:,sl]**2));u=white*np.sqrt(power*10**(-.5)/np.mean(white[sl]**2));gain=min(1.,.98*32767/max(np.max(abs(v+b))for v in x for b in (0,u)));clean=[np.rint(v*gain).astype(np.int16)for v in x];noisy=[np.rint((v+u)*gain).astype(np.int16)for v in x];snr=10*np.log10(np.mean(np.stack(clean).astype(float)[:,sl]**2)/np.mean((np.stack(noisy).astype(float)-np.stack(clean))[:,sl]**2));assert abs(snr-5)<.03
  for condition,ys in [('clean',clean),('white5',noisy)]:
   for i,(r,y)in enumerate(zip(rr,ys)):
    assert np.max(abs(y.astype(int)))<32767;key=r['key']+':'+condition;out[key]=y;rows.append(dict(r,key=key,condition=condition,group=n,body_interval=sp[i],pcm_sha=H(y),physical_release=N,gain=gain,noise_sha=None if condition=='clean'else H(u)))
  pairs.append(dict(group=n,split=k[0],snr=float(snr)))
 assert len(rows)==160
 for s in ('CAL','CHECK'):
  z={r['key']:out[r['key']]for r in rows if r['split']==s};f=P/(s+'-audio.npz');np.savez_compressed(f,**z);rr=[r for r in rows if r['split']==s];assert len(rr)==80
  (P/(s+'-board.json')).write_text(json.dumps(dict(rows=rr,archive_sha=sha(f),pairs=[r for r in pairs if r['split']==s]),indent=2)+'\n')
 print('conditions',len(rows),'seconds',sum(len(x)for x in out.values())/16000)
if __name__=='__main__':main()
