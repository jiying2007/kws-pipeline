"""Matched paired synthetic PCM with white TRAIN and fresh AM-highpass CHECK."""
import collections,json,hashlib,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_factor_kd'))
from prepare import noise
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 raw={};g=collections.defaultdict(dict)
 for root in ('piper','kitten'):
  d=J(P/(root+'-renders.json'));z=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
  for r in d['rows']:
   a=z[r['key']];assert H(a)==r['sha'];raw[r['key']]=a;g[r['family'],r['source'],r['carrier']][r['role']]=r
 rows=[];out={};pairs=[]
 for pair,(k,rs)in enumerate(sorted(g.items())):
  assert set(rs)=={0,1};n=max(r['samples']for r in rs.values());N=n+6400;sl=slice(3200,N-3200);s=rs[0]['split']
  x=[np.pad(raw[rs[i]['key']].astype(float),(3200,N-3200-rs[i]['samples']))for i in (0,1)]
  kinds=('white','am_high')if s.startswith('held')else('white',)
  noises={kind:noise(N,sl,x,[1327001,pair,j],kind)for j,kind in enumerate(kinds)}
  gain=min(1.,.98*32767/max(np.max(abs(v+u))for v in x for u in [0,*noises.values()]))
  for role,v in enumerate(x):
   r=rs[role];span=[3200+a for a in r['body_span']]
   for cond,u in [('clean',0),*noises.items()]:
    y=np.rint((v+u)*gain).astype(np.int16);key=r['key']+':'+cond;out[key]=y
    rows.append(dict(r,key=key,condition=cond,arm='original',pair=pair,body_interval=span,physical_release=N,gain=gain,pcm_sha=H(y),noise_sha=None if cond=='clean'else H(u)))
  for c,u in noises.items():pairs.append(dict(split=s,pair=pair,kind=c,joint_snr=float(20*np.log10(np.sqrt(np.mean(np.stack(x)[:,sl]**2))/np.sqrt(np.mean(u[sl]**2)))),noise_sha=H(u)))
 assert len(rows)==464 and all(np.max(np.abs(v.astype(int)))<32767 for v in out.values())
 np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,archive_sha=sha(P/'audio.npz'),scope='208 fresh renders; 160 TRAIN origins clean/white, 48 held origins clean/white/AM highpass; fixed joint5dB RMS, pair-shared noise/gain; all held retained.'),indent=2)+'\n')
 print('rows',len(rows),'seconds',sum(len(x)for x in out.values())/16000,'pairs',len(g),'noise pairs',len(pairs))
if __name__=='__main__':main()
