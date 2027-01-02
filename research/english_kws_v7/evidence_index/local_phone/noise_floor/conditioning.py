"""Strictly prefix-causal log-floor conditioning and same-capacity matched ablation."""
import numpy as np,torch
from torch import nn

def floor(x):
    # x: physical log energies. Slow increase, faster decrease, one frame at a time.
    if not len(x):return x.copy()
    out=np.empty_like(x);f=x[0].copy()
    for i,z in enumerate(x):
        f+=np.where(z>f,.015,.20)*(z-f)
        out[i]=f
    return out

def features(x,mu,sd,enabled):
    a=np.asarray(x,np.float32)
    f=(floor(a)-mu)/sd if enabled else np.zeros_like(a)
    return np.concatenate(((a-mu)/sd,f),axis=-1).astype(np.float32)

def widen(m):
    old=m.inp;new=nn.Conv1d(80,old.out_channels,1)
    with torch.no_grad():
        new.weight.zero_();new.weight[:,:40]=old.weight;new.bias.copy_(old.bias)
    m.inp=new
    return m

def augment(y,seed,span,kind):
    # TRAIN-only colored additive noise; masks alternate locally and outside body.
    rng=np.random.default_rng(seed);n=len(y);w=rng.standard_normal(n);f=np.fft.rfftfreq(n)
    exponent=float(rng.choice([-.6,-.3,.3,.6]));spec=np.fft.rfft(w)*np.maximum(f,1/max(n,1))**exponent
    z=np.fft.irfft(spec,n);z*=np.sqrt(np.mean(y.astype(float)**2)/(10**(float(rng.choice([0,5,10]))/10)*max(np.mean(z*z),1e-12)))
    lo,hi=span;lo=max(0,lo+int(rng.integers(-1280,1)));hi=min(n,hi+int(rng.integers(0,1281)))
    idx=np.arange(n);mask=np.minimum(np.clip((idx-lo)/320,0,1),np.clip((hi-idx)/320,0,1))
    if kind=='context':mask=1-mask
    a=y.astype(float)+z*mask;gain=min(1.,32000/max(1,np.max(np.abs(a))));return np.rint(a*gain).astype(np.int16)
