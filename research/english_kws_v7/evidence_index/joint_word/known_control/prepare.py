"""Shared physical noise/gain per entire crossed family-root-carrier group."""
import collections,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));H=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 g=collections.defaultdict(list);raw={}
 for root in ('piper','kitten'):
  f=P/(root+'-renders.npz');d=J(P/(root+'-renders.json'));assert sha(f)==d['archive_sha'];z=np.load(f)
  for r in d['rows']:
   x=z[r['key']];assert H(x)==r['sha'];raw[r['i']]=x;g[r['family'],root,r['carrier']].append(r)
 rows=[];out={};groups=[]
 for k,(key,rr)in enumerate(sorted(g.items())):
  rr=sorted(rr,key=lambda r:(r['onset'],r['role']));assert len(rr)==(4 if rr[0]['kind']=='extension'else 2)
  N=max(r['samples']for r in rr)+6400;sl=slice(3200,N-3200);x=[np.pad(raw[r['i']].astype(float),(3200,N-3200-r['samples']))for r in rr]
  u=np.random.default_rng(np.random.SeedSequence([1337002,k])).normal(size=N);u*=np.sqrt(np.mean(np.stack(x)[:,sl]**2)*10**(-.5)/np.mean(u[sl]**2));gain=min(1.,.98*32767/max(np.max(abs(v+b))for v in x for b in (0,u)));a=[np.rint(v*gain).astype(np.int16)for v in x];b=[np.rint((v+u)*gain).astype(np.int16)for v in x];snr=float(10*np.log10(np.mean(np.stack(a)[:,sl].astype(float)**2)/np.mean((np.stack(b)[:,sl].astype(float)-np.stack(a)[:,sl].astype(float))**2)));assert abs(snr-5)<.03
  for condition,ys in [('clean',a),('white5',b)]:
   for r,y in zip(rr,ys):
    assert np.max(abs(y.astype(int)))<32767;rid=str(r['i'])+':'+condition;out[rid]=y;rows.append(dict(r,key=rid,group=k,condition=condition,body_interval=[3200+s for s in r['body_span']],two_interval=[3200+s for s in r['two_span']],pcm_sha=H(y),physical_release=N,gain=gain,noise_sha=None if condition=='clean'else H(u)))
  groups.append(dict(group=k,family=key[0],root=key[1],carrier=key[2],roles=len(rr),snr=snr))
 assert len(rows)==192 and len(groups)==24
 f=P/'audio.npz';np.savez_compressed(f,**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,groups=groups,archive_sha=sha(f)),indent=2)+'\n');print('conditions',len(rows),'seconds',sum(len(x)for x in out.values())/16000)
if __name__=='__main__':main()
