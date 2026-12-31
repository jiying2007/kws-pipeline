import hashlib,json,collections,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_factor_kd'))
from noise_audit import band
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 b=J(P/'board.json');z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==b['archive_sha'];cl={(r['pair'],r['role']):r for r in b['rows']if r['condition']=='clean'};g=collections.defaultdict(list)
 for r in b['rows']:
  y=z[r['key']];assert H(y)==r['pcm_sha']
  if r['condition']=='clean':continue
  c=cl[r['pair'],r['role']];x=z[c['key']];assert H(x)==c['pcm_sha']and len(x)==len(y)
  d=y.astype(float)-x.astype(float);w=slice(3200,len(y)-3200);lo,hi=r['body_interval'];bp=band(d[w]);q=band(x[lo:hi]);n=band(d[lo:hi])
  g[r['split']+'|'+r['condition']].append(dict(snr=float(10*np.log10(np.sum(x[w].astype(float)**2)/np.sum(d[w]**2))),fraction=bp/bp.sum(),body_band=10*np.log10(q/n),rails=int((abs(y.astype(int))>=32767).sum())))
 out={k:dict(n=len(v),median_snr=float(np.median([x['snr']for x in v])),noise_fraction=np.mean([x['fraction']for x in v],0).tolist(),body_band_snr=np.median([x['body_band']for x in v],0).tolist(),rails=sum(x['rails']for x in v))for k,v in g.items()}
 (P/'noise-aggregate.json').write_text(json.dumps(dict(scope='Measured quantized PCM differences; joint5dB, per-role SNR varies. All rows retained.',metrics=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
