"""Local acoustic diagnostics around a role-neutral proposed onset; not phonetic truth."""
import numpy as np
from numpy_pcm_fbank import mel80

def lpc_formants(frame,sr=16000,order=14):
    x=np.asarray(frame,dtype=float)
    if x.shape!=(400,)or not np.isfinite(x).all():raise ValueError('expected 25 ms')
    x=x-x.mean();x=x-.97*np.r_[x[0],x[:-1]];x=x*np.hanning(len(x));r=np.correlate(x,x,'full')[len(x)-1:len(x)+order]
    if r[0]<1e-9:return np.zeros(3),np.zeros(3)
    A=r[np.abs(np.arange(order)[:,None]-np.arange(order)[None,:])]+np.eye(order)*max(1e-8,r[0]*1e-5)
    a=np.linalg.solve(A,-r[1:order+1]);roots=np.roots(np.r_[1.,a]);z=roots[(roots.imag>0)&(np.abs(roots)>1e-9)]
    f=np.angle(z)*sr/(2*np.pi);bw=-sr/np.pi*np.log(np.abs(z));f=np.sort(f[(f>100)&(f<4000)&(bw>0)&(bw<700)])
    ans=np.zeros(3);seen=np.zeros(3);n=min(3,len(f));ans[:n]=f[:n]/4000;seen[:n]=1
    return ans,seen

def onset_features(pcm,midpoint_samples):
    """Seven aligned frame windows; anchor independently proposed outside this function."""
    x=np.asarray(pcm)
    if x.ndim!=1 or x.dtype!=np.int16:raise ValueError('expected PCM16')
    first=int(round((midpoint_samples-200)/160))-3
    if first<0 or (first+6)*160+400>len(x):return None
    raw=x[first*160:(first+6)*160+400];fr=np.lib.stride_tricks.sliding_window_view(raw,400)[::160].astype(float)/32768;assert len(fr)==7
    mel=mel80(raw).astype(float).reshape(7,20,4).mean(2);mel-=mel.mean(1,keepdims=True);power=abs(np.fft.rfft(fr*np.hanning(400),n=512,axis=1))**2;freq=np.fft.rfftfreq(512,1/16000);energy=np.mean(fr*fr,axis=1);lo=power[:,(freq>=80)&(freq<500)].sum(1);mid=power[:,(freq>=500)&(freq<2000)].sum(1);hi=power[:,(freq>=2000)&(freq<7000)].sum(1);cent=(power@freq)/(power.sum(1)+1e-12)/8000;corr=np.fft.irfft(abs(np.fft.rfft(fr,n=1024,axis=1))**2,n=1024,axis=1)[:,40:161];period=np.max(corr,axis=1)/(energy*400+1e-16)
    feat=[]
    for i,row in enumerate(fr):
        f,s=lpc_formants(row);feat.append(np.r_[10*np.log10((energy[i]+1e-12)/(energy.max()+1e-12))/40,10*np.log10((mid[i]+1e-12)/(lo[i]+1e-12))/40,10*np.log10((hi[i]+1e-12)/(lo[i]+1e-12))/40,cent[i],period[i],f,s])
    a=np.asarray(feat).ravel();b=mel.ravel();return dict(physical=a,spectral=b,joint=np.r_[a,b],interval=[first,first+7])
