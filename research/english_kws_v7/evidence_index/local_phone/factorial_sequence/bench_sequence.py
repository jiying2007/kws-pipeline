from pathlib import Path
import json,time,numpy as np,torch
from train_margin import load_init,J,sha,H,extract
P=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=J(P/'flite/check-manifest.json');z=np.load(P/'flite/check-audio.npz');r=next(r for r in d['rows']if r['split']=='LOCKED'and r['condition']=='white5');y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];a={}
 for arm in ('frozen','dense','sequence'):
  m,mu,sd,_=load_init();m=m.trunk.eval()
  if arm!='frozen':m.load_state_dict(torch.load(P/(arm+'-model.pt'),weights_only=True))
  x=torch.tensor((extract(y)-mu)/sd)[None]
  with torch.no_grad():
   for _ in range(10):m(x)
   ts=[]
   for _ in range(80):
    t=time.perf_counter();m(x);ts.append((time.perf_counter()-t)*1000)
  a[arm]=dict(params=sum(v.numel()for v in m.parameters()),weight_bytes=4*sum(v.numel()for v in m.parameters()),frames=x.shape[1],median_ms=float(np.median(ts)),p95_ms=float(np.quantile(ts,.95)))
 (P/'bench-aggregate.json').write_text(json.dumps(dict(scope='x86 single-thread trunk only, not front end/ARM/SSC305',arms=a),indent=2)+'\n');print(a)
if __name__=='__main__':main()
