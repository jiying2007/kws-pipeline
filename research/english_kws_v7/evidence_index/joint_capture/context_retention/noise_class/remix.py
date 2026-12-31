"""Frozen V1324 same-seed historical/white 5 dB comparison."""
import collections,hashlib,json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context'
J=lambda p:json.loads(p.read_text());H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
BANDS=[(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000.0001)]
def bandpower(x):
 x=np.asarray(x,dtype=float);s=np.abs(np.fft.rfft(x))**2/len(x)**2
 if len(x)%2==0:s[1:-1]*=2
 else:s[1:]*=2
 f=np.fft.rfftfreq(len(x),1/16000)
 return np.array([s[(f>=lo)&(f<hi)].sum()for lo,hi in BANDS])
def measure(x,n):
 s=bandpower(x);q=bandpower(n)
 return dict(snr=float(10*np.log10(s.sum()/q.sum())),band_snr=(10*np.log10(s/q)).tolist(),noise_fraction=(q/q.sum()).tolist())
def main():
 board=J(C/'board.json');audio=np.load(C/'audio.npz')
 if sha(C/'audio.npz')!=board['archive_sha']:raise ValueError('board hash')
 raw={}
 for root in ('piper','kitten'):
  d=J(C/(root+'-renders.json'));z=np.load(C/(root+'-renders.npz'))
  if sha(C/(root+'-renders.npz'))!=d['archive_sha']:raise ValueError('render archive')
  for r in d['rows']:
   if H(z[r['key']])!=r['sha']:raise ValueError('render hash')
   raw[r['key']]=z[r['key']]
 g=collections.defaultdict(dict)
 for r in board['rows']:
  if r['split'] in ('held','full'):g[r['pair']][r['role'],r['condition']]=r
 out={};rows=[];pairs=[]
 for pair,rs in sorted(g.items()):
  a,b=[rs[i,'clean']for i in (0,1)];N=a['physical_release'];n=N-6400;sl=slice(3200,3200+n)
  x=[np.pad(raw[str(r['i'])].astype(float),(3200,N-3200-r['samples']))for r in (a,b)]
  rng=np.random.default_rng(np.random.SeedSequence([1324001,pair]));w=rng.normal(size=N);old=.74*lfilter([1],[1,-.91],w)+.26*w
  joint=np.sqrt(np.mean(np.stack(x)[:,sl]**2))
  norm=lambda u:u/np.sqrt(np.mean(u[sl]**2))*joint*10**(-5/20)
  old=norm(old);white=norm(w);gain=a['gain']
  if H(old)!=a['noise_sha']:raise ValueError('noise replay drift')
  # Historical gain must also be safe for white; do not silently change old PCM.
  if max(np.max(abs((v+white)*gain))for v in x)>=32767:raise ValueError('white clip would confound gain')
  for role,v in enumerate(x):
   c,h=rs[role,'clean'],rs[role,'5dB'];cp=np.rint(v*gain).astype(np.int16);hp=np.rint((v+old)*gain).astype(np.int16)
   if H(cp)!=c['pcm_sha'] or H(hp)!=h['pcm_sha'] or not np.array_equal(audio[c['key']],cp) or not np.array_equal(audio[h['key']],hp):raise ValueError('old PCM replay drift')
   wp=np.rint((v+white)*gain).astype(np.int16)
   for cond,p,u in [('historical',hp,old),('white',wp,white)]:
    key=c['key']+'|'+cond;out[key]=p
    lo,hi=c['body_interval']; body=slice(lo,hi)
    # Achieved effective noise including PCM quantization, no shift/gain changes.
    diff=p.astype(float)-cp.astype(float)
    rows.append(dict(c,key=key,original_clean=c['key'],original_historical=h['key'],condition=cond,pcm_sha=H(p),noise_sha=H(u),broad=measure(cp[sl],diff[sl]),body_metrics=measure(cp[body],diff[body])))
  pairs.append(dict(pair=pair,gain=gain,history_joint=10*np.log10(joint**2/np.mean(old[sl]**2)),white_joint=10*np.log10(joint**2/np.mean(white[sl]**2))))
 if len(rows)!=128:raise ValueError('panel size')
 np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,archive_sha=sha(P/'audio.npz'),scope='Frozen same sample grid, pair-shared w and historical gain. Held plus full support as exposed absent-query negatives; neither used for new fit. White color only, one noise realization per pair.'),indent=2)+'\n')
 for c in ('historical','white'):
  q=[r for r in rows if r['condition']==c]
  print(c,len(q),'broad',np.median([r['broad']['snr']for r in q]),'body',np.median([r['body_metrics']['snr']for r in q]),'band fraction',np.mean([r['broad']['noise_fraction']for r in q],0),'body band SNR',np.median([r['body_metrics']['band_snr']for r in q],0),flush=True)
if __name__=='__main__':main()
