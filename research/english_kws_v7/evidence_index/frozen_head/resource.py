"""Host-only query scoring cost, not full pipeline or ARM."""
import time,json
from pathlib import Path
import numpy as np,torch
from runtime import load,score,queries,J
P=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');keys,Q=queries(d,'CAL');x=np.zeros((100,64),np.float32);ends=np.arange(8,101,4);out={}
 for arm in ('baseline','point','geometry'):
  s=load(arm);ss=[]
  for i in range(30):
   a=time.perf_counter();score(s,x,ends,Q);ss.append((time.perf_counter()-a)*1000)
  out[arm]=dict(head_params=sum(p.numel()for p in s[0].parameters()),queries=len(Q),windows=len(ends),median_host_ms_per_audio_second=float(np.median(ss)),p95=float(np.quantile(ss,.95)))
 (P/'resource-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
