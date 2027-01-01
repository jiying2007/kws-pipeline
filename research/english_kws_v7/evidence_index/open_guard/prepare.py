"""Balanced conditions for pairs, unrelated words grouped only to share noise."""
import collections,json,hashlib,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1328_band_snr'))
from band_control import make_noise,metrics
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 raw={};g=collections.defaultdict(list)
 for root in ('piper','kitten'):
  d=J(P/(root+'-renders.json'));z=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
  for r in d['rows']:
   x=z[r['key']];assert H(x)==r['sha'];raw[r['key']]=x
   group=r['family']if r['kind']=='pos'else 8+((r['family']-8)//2)
   g[r['split'],r['source'],r['carrier'],r['kind'],group].append(r)
 rows=[];out={};pairs=[]
 for n,(k,rr)in enumerate(sorted(g.items())):
  rr=sorted(rr,key=lambda r:r['i']);assert len(rr)==2
  N=max(r['samples']for r in rr)+6400;sl=slice(3200,N-3200);x=[np.pad(raw[r['key']].astype(float),(3200,N-3200-r['samples']))for r in rr];sp=[[3200+a for a in r['body_span']]for r in rr]
  noise,ratios=make_noise(x,sp,sl,[1331001,n],[0]);noise.pop('white_match0')
  gain=min(1.,.98*32767/max(np.max(abs(v+u))for v in x for u in [0,*noise.values()]));clean=[np.rint(v*gain).astype(np.int16)for v in x]
  for cond,u in [('clean',0),*noise.items()]:
   y=[np.rint((v+u)*gain).astype(np.int16)for v in x];assert all(np.max(abs(v.astype(int)))<32767 for v in y)
   if cond!='clean':
    m=metrics(clean,y,sp,sl);assert abs(m['broad_db']-5)<.03
    if cond=='protected0':assert abs(m['high_body_db'])<.15
    pairs.append(dict(split=k[0],kind=k[3],group=n,condition=cond,**m))
   for i,r in enumerate(rr):
    key=r['key']+':'+cond;out[key]=y[i];rows.append(dict(r,key=key,condition=cond,group=n,body_interval=sp[i],pcm_sha=H(y[i]),physical_release=N,gain=gain,noise_sha=None if cond=='clean'else H(u)))
 assert len(rows)==288 and len({r['key']for r in rows})==288
 for split in ('CAL','CHECK'):
  a={r['key']:out[r['key']]for r in rows if r['split']==split};f=P/(split+'-audio.npz');np.savez_compressed(f,**a);(P/(split+'-board.json')).write_text(json.dumps(dict(rows=[r for r in rows if r['split']==split],pairs=[r for r in pairs if r['split']==split],archive_sha=sha(f),scope='Independent lexical/voice split; body intervals only for evaluation/noise generation, not scoring.'),indent=2)+'\n')
 print('conditions',len(rows),'seconds',sum(len(v)for v in out.values())/16000,flush=True)
if __name__=='__main__':main()
