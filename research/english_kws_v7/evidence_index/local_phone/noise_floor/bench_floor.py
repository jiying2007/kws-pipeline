import ctypes as C,time,json,numpy as np,torch
from pathlib import Path
from conditioning import floor,features,widen
from train_margin import load_init,J,extract,sha
P=Path(__file__).resolve().parent
class State(C.Structure):_fields_=[('floor',C.c_float*40),('initialized',C.c_int)]
def main():
    lib=C.CDLL(str(P/'libfloor.so'));ptr=np.ctypeslib.ndpointer(dtype=np.float32,ndim=2,flags='C_CONTIGUOUS')
    lib.kws_floor_reset.argtypes=[C.POINTER(State)];lib.kws_floor_process.argtypes=[C.POINTER(State),ptr,ptr,C.c_size_t]
    x=np.random.default_rng(1372).normal(-4,5,(19743,40)).astype(np.float32);y=np.empty_like(x);st=State();lib.kws_floor_reset(C.byref(st));off=0;rng=np.random.default_rng(12);calls=0
    t=time.monotonic()
    while off<len(x):
        n=min(int(rng.integers(1,60)),len(x)-off);lib.kws_floor_process(C.byref(st),x[off:off+n],y[off:off+n],n);off+=n;calls+=1
    dur=time.monotonic()-t;err=float(np.max(abs(y-floor(x))));assert err<5e-6
    D=J(P/'check/check-manifest.json');A=np.load(P/'check/check-audio.npz');r=D['rows'][0];z=extract(A[r['pcm_key']]);results={}
    torch.set_num_threads(1)
    for arm in ('frozen','control','conditioned','consistency'):
        m,mu,sd,_=load_init();m=m.trunk.eval()
        if arm!='frozen':
            m=widen(m);m.load_state_dict(torch.load(P/(arm+'-model.pt'),weights_only=True))
        x=features(z,mu,sd,arm in ('conditioned','consistency'));x=torch.tensor(x[:,:40]if arm=='frozen'else x)[None]
        with torch.no_grad():
            for _ in range(10):m(x)
            times=[]
            for _ in range(60):
                t=time.perf_counter();m(x);times.append((time.perf_counter()-t)*1000)
        results[arm]=dict(params=sum(p.numel()for p in m.parameters()),weight_bytes=4*sum(p.numel()for p in m.parameters()),p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),input_frames=len(z),rtf=float(np.median(times)/(len(z)*10)))
    a=dict(scope='host x86 one-thread utterance forward only, not C11 model runtime or SSC305; C11 floor standalone',frames=len(y),cells=y.size,calls=calls,seconds=dur,max_error=err,state_bytes=C.sizeof(State),models=results)
    (P/'bench-aggregate.json').write_text(json.dumps(a,indent=2)+'\n');print(a)
if __name__=='__main__':main()
