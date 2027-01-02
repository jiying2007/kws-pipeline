"""Independent C11 head parity, host timing only; not integrated into SSC305."""
import ctypes as C,time,subprocess,json,torch,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
from train_head import Head
from fixed_prepare import J,sha
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 subprocess.run(['gcc','-std=c11','-O3','-Wall','-Wextra','-Werror','-shared','-fPIC',str(P/'direct_head.c'),'-o',str(P/'libdirect_head.so')],check=True)
 f=C.CDLL(str(P/'libdirect_head.so')).fixed_head;D=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');f.argtypes=[D]*6;f.restype=None
 rng=np.random.default_rng(1377);x=rng.standard_normal((256,8,64)).astype(np.float32);out={}
 for arm in ('compact','tdt'):
  model=Head().eval();p=P/(arm+'-head.pt');assert sha(p)==J(P/(arm+'-fit.json'))['head_sha'];model.load_state_dict(torch.load(p,weights_only=True));w=[a.detach().numpy().copy()for a in model.parameters()]
  ref=model(torch.tensor(x)).detach().numpy();y=np.zeros_like(ref);lat=[]
  for i in range(len(x)):
   t=time.perf_counter_ns();f(x[i],*w,y[i]);lat.append((time.perf_counter_ns()-t)/1000)
  err=float(abs(y-ref).max());assert err<2e-4,err;out[arm]=dict(examples=len(x),max_abs_logit_err=err,host_head_p50_us=float(np.percentile(lat,50)),p99_us=float(np.percentile(lat,99)),params=sum(a.size for a in w),bytes=sum(a.nbytes for a in w))
 (P/'bench-aggregate.json').write_text(json.dumps(dict(scope='C11 host head parity only; feature extraction not included, no ARM',arms=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
