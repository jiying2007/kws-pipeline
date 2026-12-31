"""Measure actual PCM differences, not just nominal broadband noise."""
import hashlib,json,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
B=[(0,500),(500,1000),(1000,2000),(2000,4000),(4000,8000.01)]
def band(x):
 p=abs(np.fft.rfft(x))**2/len(x)**2;p[1:-1 if len(x)%2==0 else None]*=2;f=np.fft.rfftfreq(len(x),1/16000)
 return np.array([p[(f>=a)&(f<b)].sum()for a,b in B])
def main():
 b=J(P/'board.json');z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==b['archive_sha'];old={};lookup={}
 for s,folder in [('base',R/'v1320_grounded'),('context',R/'v1324_context')]:
  c=J(folder/'board.json');a=np.load(folder/'audio.npz');assert sha(folder/'audio.npz')==c['archive_sha'];old[s]=a;lookup[s]={r['key']:r for r in c['rows']}
 held={(r['pair'],r['role']):r for r in b['rows']if r['split']=='held'and r['condition']=='clean'}
 g=collections.defaultdict(list)
 for r in b['rows']:
  if r['condition']=='clean':continue
  y=z[r['key']];assert H(y)==r['pcm_sha']
  if r['split']=='held':
   c=held[r['pair'],r['role']];x=z[c['key']];assert H(x)==c['pcm_sha']
  else:
   s='base'if r['split']=='base'else'context';c=lookup[s][r['original_clean']];x=old[s][c['key']];assert H(x)==c['pcm_sha']
  assert len(x)==len(y);d=y.astype(float)-x.astype(float);lo,hi=r['body_interval']
  w=slice(3200,len(y)-3200);p=band(d[w]);q=band(x[lo:hi]);n=band(d[lo:hi])
  g[r['split']+'|'+r['condition']].append(dict(broad=float(10*np.log10(np.sum(x[w].astype(float)**2)/np.sum(d[w]**2))),fraction=p/p.sum(),body_snr=10*np.log10(q/n),rail=int((abs(y.astype(int))>=32767).sum())))
 out={k:dict(n=len(v),broad_median=float(np.median([x['broad']for x in v])),noise_band_fraction=np.mean([x['fraction']for x in v],0).tolist(),body_band_snr_median=np.median([x['body_snr']for x in v],0).tolist(),rail=sum(x['rail']for x in v))for k,v in g.items()}
 (P/'noise-aggregate.json').write_text(json.dumps(dict(scope='Quantized paired PCM, role SNR differs from fixed joint 5dB. Modulated highpass independent from white, held independent pair seed.',bands=B,metrics=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
