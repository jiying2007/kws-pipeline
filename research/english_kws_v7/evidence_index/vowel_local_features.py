"""Fixed-interval physical measurements. Bounds must come from an explicit receipt.
No automatic phoneme segmentation or observer qualification.
"""
import numpy as np
def local_features(pcm,sr,start,end):
 x=np.asarray(pcm,dtype=float)
 if x.ndim!=1 or not 8000<=sr<=48000 or not 0<=start<end<=len(x) or not np.isfinite(x).all():raise ValueError('PCM or interval')
 n=int(round(.025*sr))
 if end-start<n:return None
 centers=[int(round(start+q*(end-start))) for q in (.25,.5,.75)]
 xx=[];ff=[]
 for c in centers:
  lo=c-n//2
  if lo<start or lo+n>end:continue
  a=x[lo:lo+n]
  if np.max(abs(a))<=0:continue
  a=a-a.mean();w=np.hanning(n)
  # Fixed band log-relative energy, unpreemphasized.
  p=np.abs(np.fft.rfft(a*w,n=2048))**2;freq=np.fft.rfftfreq(2048,1/sr)
  tot=p[(freq>=100)&(freq<4000)].sum()
  if tot<=0:continue
  bands=[(100,300),(300,500),(500,700),(700,1000),(1000,1500),(1500,2000),(2000,2500),(2500,3000),(3000,4000)]
  feat=[10*np.log10(max(p[(freq>=l)&(freq<h)].sum()/tot,1e-12))for l,h in bands];xx.append(feat)
  # LPC on preemphasized waveform. Order scaled to sample rate.
  b=np.concatenate([a[:1],a[1:]-.97*a[:-1]])*w;order=min(32,max(10,int(sr/1000)+2))
  corr=np.array([b[:len(b)-k]@b[k:]for k in range(order+1)])
  if corr[0]<=0:continue
  A=corr[np.abs(np.arange(order)[:,None]-np.arange(order))]
  co=np.linalg.solve(A+np.eye(order)*max(1e-10,corr[0]*1e-6),-corr[1:])
  roots=np.roots(np.r_[1.,co]);roots=roots[np.imag(roots)>0]
  fo=np.angle(roots)*sr/(2*np.pi);bw=-np.log(np.maximum(abs(roots),1e-12))*sr/np.pi
  z=sorted(f for f,b in zip(fo,bw)if 150<f<4000 and 0<b<600)
  if len(z)>=2 and 150<z[0]<1200 and 600<z[1]<3000:ff.append(z[:2])
 if not xx:return None
 spec=np.median(np.array(xx),axis=0);form=None if not ff else np.median(np.array(ff),axis=0)
 return dict(spectral=spec,formant=form,joint=None if form is None else np.r_[form/1000,spec],frames=len(xx),formant_frames=len(ff),duration_ms=1000*(end-start)/sr)
