import collections,json,hashlib,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1328_band_snr'))
from band_control import make_noise,metrics
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 raw={};g=collections.defaultdict(dict)
 for root in ('piper','kitten'):
  d=J(P/(root+'-renders.json'));z=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
  for r in d['rows']:
   a=z[r['key']];assert H(a)==r['sha'];raw[r['key']]=a;g[r['family'],r['source'],r['carrier']][r['role']]=r
 rows=[];out={};pairs=[]
 for pair,(k,rs) in enumerate(sorted(g.items())):
  assert set(rs)=={0,1};n=max(r['samples']for r in rs.values());N=n+6400;sl=slice(3200,N-3200);s=rs[0]['split']
  x=[np.pad(raw[rs[i]['key']].astype(float),(3200,N-3200-rs[i]['samples']))for i in (0,1)];sp=[[3200+a for a in rs[i]['body_span']]for i in (0,1)]
  noise,ratios=make_noise(x,sp,sl,[1329001,pair],[0]);noise.pop('white_match0')
  gain=min(1.,.98*32767/max(np.max(abs(v+u))for v in x for u in [0,*noise.values()]));clean=[np.rint(v*gain).astype(np.int16)for v in x]
  for cond,u in [('clean',0),*noise.items()]:
   y=[np.rint((v+u)*gain).astype(np.int16)for v in x];assert all(np.max(np.abs(v.astype(int)))<32767 for v in y)
   m=None if cond=='clean'else metrics(clean,y,sp,sl)
   if m is not None:
    assert abs(m['broad_db']-5)<.03
    if cond=='protected0':assert abs(m['high_body_db'])<.15
    pairs.append(dict(split=s,pair=pair,condition=cond,**m))
   for i,r in enumerate((rs[0],rs[1])):
    key=r['key']+':'+cond;out[key]=y[i];rows.append(dict(r,key=key,condition=cond,arm='original',pair=pair,body_interval=sp[i],physical_release=N,gain=gain,pcm_sha=H(y[i]),noise_sha=None if cond=='clean'else H(u)))
 assert len(rows)==144
 np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,archive_sha=sha(P/'audio.npz'),scope='Fresh 48 ordinary held originals, same pair white5/protected0 broadband5dB, joint body highband protected0, common gain; no held fit.'),indent=2)+'\n')
 print('fresh held conditions',len(rows),'duration',sum(len(a)for a in out.values())/16000)
if __name__=='__main__':main()
