"""Actual acoustic log posterior parity and threshold safety; no model tuning."""
from pathlib import Path
import sys,math,numpy as np,torch,time,json
P=Path(__file__).resolve().parent;R=P.parent
from mine_all import base_model,J,ids,sha,H
from train_data import extract
from adaptive import batch_grid,fast_grid
from torch.nn.functional import log_softmax
def main():
 torch.set_num_threads(1);m,mu,sd,b=base_model();m.eval()
 d=J(P/'check-manifest.json');Z=np.load(P/'check-audio.npz')
 qs=sorted({ids(q)for r in J(R/'v1352_local_phone/manifest.json')['rows']if r['split']=='TRAIN'for q in r['qs']})
 # Exactly one fixed row per root/condition plus extreme synthetic fixture.
 vals=[];counts=0;times=np.zeros(2);cut=math.log(.06)
 for root in ('piper','kitten'):
  for c in ('clean','white5'):
   r=next(r for r in d['rows']if r['root']==root and r['condition']==c);y=Z[r['pcm_key']]
   assert H(y)==r['pcm_sha']
   with torch.no_grad():z=log_softmax(m(torch.tensor((extract(y)-mu)/sd)[None])[0],dim=-1).numpy().astype(float)
   ends=np.arange(8,len(z)+1,4)
   for u in sorted(set(map(len,qs))):
    q=[w for w in qs if len(w)==u];t=time.process_time();g=batch_grid(z,q,ends);t1=time.process_time();f=fast_grid(z,q,ends);t2=time.process_time();times+=np.array([t1-t,t2-t1]);valid=g>=cut
    assert np.array_equal(valid,f>=cut)
    if valid.any():vals.append(float(np.max(abs(g[valid]-f[valid]))))
    counts+=int(valid.sum())
 # Deliberately impossible path underflows but cannot cross the cut.
 z=np.full((80,40),-1000.);z[:,0]=0;e=np.array([80]);q=[tuple(range(1,9))]
 g=batch_grid(z,q,e);f=fast_grid(z,q,e);assert np.array_equal(g>=cut,f>=cut) and not (f>=cut).any()
 v=dict(scope='4 actual independent PCM forward parity only, no fitting; extreme underflow fixture',query_count=len(qs),valid_cells=counts,max_error=max(vals,default=0.),cpu_seconds=times.tolist(),speedup=float(times[0]/times[1]),base=b)
 (P/'real-parity-aggregate.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
if __name__=='__main__':main()
