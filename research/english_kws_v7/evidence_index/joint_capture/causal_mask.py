"""Causal fixed-latency real magnitude-mask WOLA and band features, research only."""
import numpy as np
N=320;H=160;B=32;F=N//2+1
WIN=np.sin(np.pi*(np.arange(N)+.5)/N).astype(np.float32)
GROUP=np.minimum(np.arange(F)//5,B-1)
POOL=np.stack([(GROUP==k).astype(np.float32) for k in range(B)])
CNT=POOL.sum(1)
def stft(x):
 x=np.asarray(x,np.float32)
 if x.ndim==1:x=x[:,None]
 if x.ndim!=2 or not np.isfinite(x).all() or len(x)%H:raise ValueError('expected finite hop-aligned samples')
 a=np.pad(x,((H,H),(0,0)))
 z=np.lib.stride_tricks.sliding_window_view(a,N,axis=0)[::H]
 # frame starts at -H,0,H,...,last H-ending. Frame availability n+N.
 return np.fft.rfft(z*WIN,axis=-1).astype(np.complex64)
def band_sum(x):return x@POOL.T
def features(Z):
 if Z.ndim!=3 or Z.shape[1:]!=(2,F):raise ValueError('bad STFT')
 a,b=Z[:,0],Z[:,1]
 pa=band_sum(np.abs(a)**2);pb=band_sum(np.abs(b)**2);cross=band_sum(a*np.conj(b))
 den=np.sqrt(pa*pb+1e-10)
 ph=np.clip(cross.real/den,-1,1);pi=np.clip(cross.imag/den,-1,1)
 return np.concatenate([np.log(np.maximum(pa/CNT,1e-8)),np.log(np.maximum(pb/CNT,1e-8)),ph,pi],1).astype(np.float32)
def target_mask(X,S):
 # Bounded phase-sensitive least squares in each band; no target information used by inference.
 x=X[:,0];t=S[:,0];w=band_sum(np.abs(x)**2);num=band_sum((t*np.conj(x)).real)
 return np.clip(num/np.maximum(w,1e-10),0,1).astype(np.float32),w.astype(np.float32)
def reconstruct(Z,mask):
 # Finalized physical output sample zero is emitted at wall-clock N. Cropping retains no lookahead beyond this delay.
 if Z.ndim!=2 or Z.shape[1]!=F or mask.shape not in ((len(Z),F),(len(Z),B)):raise ValueError('mask shape')
 if mask.shape[1]==B:mask=mask[:,GROUP]
 if not np.isfinite(mask).all() or np.any(mask<0) or np.any(mask>1):raise ValueError('bad mask')
 nf=len(Z);L=(nf-1)*H; y=np.zeros(L+2*H,np.float64);w=np.zeros_like(y)
 for i,row in enumerate(np.fft.irfft(Z*mask,n=N,axis=-1)):
  start=i*H;y[start:start+N]+=row*WIN;w[start:start+N]+=WIN**2
 raw=y[H:H+L]/np.maximum(w[H:H+L],1e-10)
 out=np.zeros(L,np.float32)
 if L>N:out[N:]=raw[:L-N]
 return out
def raw_delay(x):
 a=np.zeros_like(x);a[N:]=x[:-N];return a
