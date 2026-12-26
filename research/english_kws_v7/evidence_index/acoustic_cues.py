"""Waveform-only local diagnostic cues. No phone label or detector threshold.

The caller supplies a time region (which may be hypothesis-conditioned).
Formant roots are a diagnostic estimate, not authoritative phonetic labels.
"""
import numpy as np

def _frame(x, sr):
    a=np.asarray(x,dtype=float)
    if a.ndim!=1 or len(a)<max(32,int(sr*.015)) or not np.isfinite(a).all() or not 8000<=sr<=48000:
        raise ValueError("invalid acoustic frame")
    a=a-a.mean()
    if np.mean(a*a)<1e-12:raise ValueError("silent acoustic frame")
    return a

def lpc_formants(x,sr,order=12):
    """Autocorrelation LPC pole estimates: frequency and bandwidth in Hz."""
    a=_frame(x,sr)
    if not 4<=order<len(a)//3:raise ValueError("invalid LPC order")
    a=np.r_[a[0],a[1:]-.97*a[:-1]]*np.hamming(len(a))
    r=np.correlate(a,a,'full')[len(a)-1:len(a)+order]
    R=r[np.abs(np.arange(order)[:,None]-np.arange(order)[None,:])]
    coef=np.linalg.solve(R+np.eye(order)*r[0]*1e-7,-r[1:])
    roots=np.roots(np.r_[1.,coef]);roots=roots[(roots.imag>0)&(abs(roots)<1)&(abs(roots)>1e-9)]
    rows=sorted((float(np.angle(z)*sr/(2*np.pi)),float(-np.log(abs(z))*sr/np.pi))for z in roots)
    return [(f,b)for f,b in rows if 150<f<min(5000,sr/2-100) and 0<b<700]

def voice_cues(x,sr):
    """Normalized periodic correlation, low and sibilant-band power fractions."""
    a=_frame(x,sr);n=len(a)
    lo=max(1,int(sr/450));hi=min(n//2,int(sr/75))
    if lo>=hi:raise ValueError("frame too short for periodicity")
    corr=[]
    for k in range(lo,hi+1):
        u=a[:-k];v=a[k:];den=np.sqrt((u@u)*(v@v))
        corr.append(float(u@v/max(den,1e-18)))
    p=abs(np.fft.rfft(a*np.hanning(n)))**2
    f=np.fft.rfftfreq(n,1/sr);power=p.sum()
    return dict(periodicity=float(max(corr)),low=float(p[(f>=70)&(f<=1000)].sum()/power),high=float(p[(f>=3000)&(f<=min(8000,sr/2))].sum()/power))

def center_frames(x,sr,start,end,ms=30):
    """Three fixed center windows, no search outside the region."""
    a=np.asarray(x,dtype=float)
    if not (0<=start<end<=len(a)):raise ValueError("invalid region")
    n=int(round(sr*ms/1000))
    if end-start<n:return []
    centers=[int(round(start+(end-start)*q))for q in (.25,.5,.75)]
    return [a[max(start,min(end-n,c-n//2)):max(start,min(end-n,c-n//2))+n]for c in centers]

def sibilant_region(x,sr,search_start,search_end):
    """Waveform-only high-band energy landmark; no voicing score used.
    
    Return a contiguous half-peak region measured on 20ms/5ms windows,
    or None. Search bounds are a predeclared locator, not a phone label.
    """
    a=np.asarray(x,dtype=float)
    if a.ndim!=1 or not np.isfinite(a).all() or sr<16000 or not 0<=search_start<search_end<=len(a):
        raise ValueError("invalid sibilant search")
    n=int(round(.020*sr));hop=int(round(.005*sr))
    starts=list(range(search_start,search_end-n+1,hop))
    if not starts:return None
    f=np.fft.rfftfreq(n,1/sr);band=(f>=3000)&(f<=8000)
    h=np.hanning(n);energy=np.array([float((abs(np.fft.rfft(a[i:i+n]*h))**2)[band].sum())for i in starts])
    k=int(np.argmax(energy))
    if energy[k]<1e-12:return None
    lo=hi=k;floor=.5*energy[k]
    while lo>0 and energy[lo-1]>=floor:lo-=1
    while hi+1<len(energy)and energy[hi+1]>=floor:hi+=1
    left,right=starts[lo],starts[hi]+n
    if right-left>int(.25*sr) or right-left<int(.02*sr):return None
    return left,right
