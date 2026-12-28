"""Role-neutral local transition features from explicit bounded anchor and vowel.
Independent of predicted phone identities. Not an automatic boundary detector.
"""
import numpy as np

def transition_features(pcm,sr,left,right,vowel_end):
 x=np.asarray(pcm,dtype=float)
 if x.ndim!=1 or sr<8000 or sr>48000 or not np.isfinite(x).all():raise ValueError('mono PCM')
 if any(type(t)is not int for t in (left,right,vowel_end)) or not 0<=left<=right<vowel_end<=len(x):raise ValueError('anchor bounds')
 if right-left>round(.24*sr):return None
 n=round(.02*sr);mid=(left+right)//2
 # The following reference lies within the supplied interval, not the
 # next arbitrary voiced frame in a clip.
 ref=right+min((vowel_end-right)//2,round(.045*sr))
 if ref-n//2<right or ref-n//2+n>vowel_end:return None
 def frame(c):
  lo=c-n//2
  if lo<0 or lo+n>len(x):return None
  a=x[lo:lo+n];a=a-a.mean();b=a*np.hanning(n);p=np.abs(np.fft.rfft(b,n=1024))**2
  freq=np.fft.rfftfreq(1024,1/sr);total=p[(freq>=80)&(freq<min(7900,sr/2))].sum()
  er=10*np.log10(max(np.mean(a*a),1e-14))
  bands=[(80,350),(350,700),(700,1200),(1200,1800),(1800,2500),(2500,3400),(3400,3950)]
  shape=[10*np.log10(max(p[(freq>=l)&(freq<h)].sum()/max(total,1e-14),1e-12))for l,h in bands]
  laglo=max(1,round(sr/350));laghi=min(n-2,round(sr/75))
  period=max((a[lag:]@a[:-lag])/max(1e-14,np.linalg.norm(a[lag:])*np.linalg.norm(a[:-lag]))for lag in range(laglo,laghi+1))
  # LPC higher resonances, explicitly include missing indicator.
  z=np.r_[a[:1],a[1:]-.97*a[:-1]]*np.hanning(n);order=max(10,min(30,round(sr/1000)+2))
  corr=np.array([z[:n-k]@z[k:]for k in range(order+1)]);fo=[0.,0.,0.];ok=0.
  if corr[0]>1e-12:
   mat=corr[np.abs(np.arange(order)[:,None]-np.arange(order))]
   roots=np.roots(np.r_[1.,np.linalg.solve(mat+np.eye(order)*max(1e-10,corr[0]*1e-6),-corr[1:])]);roots=roots[np.imag(roots)>0]
   f=np.angle(roots)*sr/(2*np.pi);bw=-np.log(np.maximum(abs(roots),1e-12))*sr/np.pi
   vals=sorted(q for q,b in zip(f,bw) if 150<q<min(3950,sr/2) and 0<b<650)
   if len(vals)>=3:fo=np.asarray(vals[:3])/1000.;ok=1.
  return np.r_[er,shape,period,fo,ok]
 a=[frame(mid+round(t*sr/1000))for t in (-40,-20,0,20,40)];r=frame(ref)
 if any(z is None for z in a) or r is None:return None
 a=np.stack(a)
 # Raw shape and periodicity vs the same dimensions relative to the
 # adjacent vowel. F1/F2/F3 difference valid only when both estimates exist.
 rel=a-r
 for i in range(len(a)):
  if not(a[i,-1]and r[-1]):rel[i,-4:-1]=0.
  rel[i,-1]=a[i,-1]*r[-1]
 raw=a.ravel();norm=rel.ravel()
 return dict(raw=raw,normalized=norm,joint=np.r_[raw,norm])
