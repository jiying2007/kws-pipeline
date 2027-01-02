"""C11 decoder O0/O2/O3 actual evidence parity and native-loop host CPU."""
from pathlib import Path
import sys,ctypes as C,numpy as np,torch,json,time
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract
sys.path.insert(0,str(P))
from bottleneck import Evidence,numpy_path
from normalized import NormalizedEvidence
from train_margin import load_init
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);m,mu,sd,b=load_init();arm=sys.argv[1]
 if arm!='baseline':
  f=J(P/(arm+'-fit.json'));fp=P/(arm+'-model.pt');assert sha(fp)==f['sha'];m=NormalizedEvidence(m.trunk,arm);m.load_state_dict(torch.load(fp,weights_only=True))
 m.eval();d=J(P/'check/check-manifest.json');Z=np.load(P/'check/check-audio.npz');rr=[r for r in d['rows']if r['root']=='piper' and r['voice']==0 and r['carrier']==0 and r['condition']=='white5'];pcm=np.tile(np.concatenate([Z[r['pcm_key']]for r in rr]),2)[:320000];q={r['family']:[ids(v)for v in r['qs']]for r in d['rows']if r['intent']};Q=[list(x)for _,v in sorted(q.items())for x in v];x=(extract(pcm)-mu)/sd
 with torch.no_grad():_,v=m(torch.tensor(x)[None])
 e=np.ascontiguousarray(v[0].numpy(),np.float64);ref=np.stack([numpy_path(e,q)for q in Q],1);dp=C.POINTER(C.c_double);ip=C.POINTER(C.c_uint);lens=np.array([len(x)for x in Q],np.uint32);qs=np.zeros((len(Q),8),np.uint32)
 for i,v in enumerate(Q):qs[i,:len(v)]=v
 results={}
 for suffix in ('_O0','','_O3'):
  f=C.CDLL(str(P/('libbottleneck'+suffix+'.so')));f.bn_state_bytes.restype=C.c_uint;f.bn_init.argtypes=[C.c_void_p,C.c_uint,ip,ip];f.bn_step.argtypes=[C.c_void_p,dp,dp];f.bn_run.argtypes=[C.c_void_p,dp,C.c_uint,dp];z=np.empty_like(ref);times=[]
  for j in range(6):
   s=C.create_string_buffer(f.bn_state_bytes());assert f.bn_init(s,len(Q),lens.ctypes.data_as(ip),qs.ctypes.data_as(ip))==0
   a=time.process_time();assert f.bn_run(s,e.ctypes.data_as(dp),len(e),z.ctypes.data_as(dp))==0;dt=time.process_time()-a
   if j:times.append(dt)
   np.testing.assert_allclose(z,ref,atol=1e-8,rtol=1e-8)
  # Nonfinite invalid input must fail, no advancing state, then exact output.
  s=C.create_string_buffer(f.bn_state_bytes());assert f.bn_init(s,len(Q),lens.ctypes.data_as(ip),qs.ctypes.data_as(ip))==0
  bad=e[0].copy();bad[0]=np.nan;tmp=np.zeros(len(Q));assert f.bn_step(s,bad.ctypes.data_as(dp),tmp.ctypes.data_as(dp))==-1
  assert f.bn_step(s,e[0].ctypes.data_as(dp),tmp.ctypes.data_as(dp))==0;np.testing.assert_allclose(tmp,ref[0])
  badq=qs.copy();badq[0,0]=99;assert f.bn_init(s,len(Q),lens.ctypes.data_as(ip),badq.ctypes.data_as(ip))==-1;assert f.bn_step(s,e[0].ctypes.data_as(dp),tmp.ctypes.data_as(dp))==-1
  results[suffix or '_O2']=dict(cpu_ms_per_s=float(np.median(times)*1000/(len(pcm)/16000)),max_parity=float(abs(z-ref).max()),state_bytes=f.bn_state_bytes(),replays=len(times))
 (P/(arm+'-bench-aggregate.json')).write_text(json.dumps(dict(scope='actual 20s prefix x86 native decoder loop only; no ARM or full C encoder',queries=len(Q),frames=len(e),results=results),indent=2)+'\n');print(arm,results)
if __name__=='__main__':main()
