"""Same 12 fresh CHECK clips, single Torch thread CPU/wall encoder benchmark."""
from pathlib import Path
import sys,json,time
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,extract,sha,H
from local_model import Local
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');Z=np.load(P/'check-audio.npz');base,mu,sd,esh=load_encoder('baseline');models={'frozen':base}
 for a in ('scratch_dense','warm_dense','warm_pair'):
  fp=P/(a+'-model.pt');f=J(P/(a+'-fit.json'))
  if sha(fp)!=f['sha']:raise ValueError('weights')
  m=Local(64).eval();m.load_state_dict(torch.load(fp,weights_only=True));models[a]=m
 xs=[]
 for r in [r for r in d['rows']if r['split']=='CHECK'and r['root']=='piper'and r['condition']=='clean'][:12]:
  y=Z[r['pcm_key']]
  if H(y)!=r['pcm_sha']:raise ValueError('PCM')
  xs.append(y)
 t=sum(map(len,xs))/16000;out={}
 for a,m in models.items():
  vv=[]
  for rep in range(4):
   s=time.process_time();w=time.perf_counter()
   with torch.no_grad():
    for y in xs:m(torch.tensor((extract(y)-mu)/sd)[None])
   if rep:vv.append([(time.process_time()-s)*1000/t,(time.perf_counter()-w)*1000/t])
  out[a]=dict(cpu_wall_ms_per_audio_sec=vv,median=np.median(vv,0).tolist(),params=sum(v.numel()for v in m.parameters()))
 (P/'host-aggregate.json').write_text(json.dumps(dict(scope='Torch host timing, native library concurrency not controlled; no ARM claim',seconds=t,arms=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
