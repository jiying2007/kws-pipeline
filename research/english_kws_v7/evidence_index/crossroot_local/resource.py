"""CPU single-thread approximate network-only timing; no C/A32 or end-to-end claim."""
import numpy as np,torch,time,json
from pathlib import Path
from local_model import Local
from train import sha
P=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=json.loads((P/'fit.json').read_text());out={}
 for arm,x in d['arms'].items():
  m=Local().eval();fp=P/(arm+'-model.pt');assert sha(fp)==x['sha'];m.load_state_dict(torch.load(fp,weights_only=True));inp=torch.zeros(1,100,40);dt=[]
  with torch.no_grad():
   for _ in range(10):m(inp)
   for _ in range(80):
    t=time.perf_counter();m(inp);dt.append((time.perf_counter()-t)*1000)
  out[arm]=dict(median_ms_per_audio_sec=float(np.median(dt)),p95=float(np.percentile(dt,95)),params=sum(p.numel()for p in m.parameters()),fp32_bytes=sum(p.numel()*p.element_size()for p in m.parameters()))
 (P/'resources.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
