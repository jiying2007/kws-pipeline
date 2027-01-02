"""Single-thread host trunk benchmark, not SSC305."""
import sys,json,time,torch,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent;B=P.parent/'v1373_factorial';sys.path.insert(0,str(B))
from train_margin import load_init,J,sha
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);x=torch.zeros(1,191,40);out={}
 for arm in ('base','control','occurrence','timing'):
  m,*_=load_init();m=m.trunk.eval();f=B/'sequence_ax-model.pt' if arm=='base'else P/(arm+'-model.pt');assert sha(f)==J(f.with_name(f.name.replace('-model.pt','-fit.json')))['sha'];m.load_state_dict(torch.load(f,weights_only=True))
  with torch.no_grad():
   for _ in range(20):m(x)
   a=[]
   for _ in range(100):
    t=time.perf_counter_ns();m(x);a.append((time.perf_counter_ns()-t)/1e6)
  out[arm]=dict(sha=sha(f),params=sum(p.numel()for p in m.parameters()),parameter_bytes=sum(p.numel()*p.element_size()for p in m.parameters()),p50_ms=float(np.percentile(a,50)),p99_ms=float(np.percentile(a,99)),frames=191,threads=1)
 (P/'bench-aggregate.json').write_text(json.dumps(dict(scope='host trunk only, no front end/CTC; concurrent audit possible, not ARM',arms=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
