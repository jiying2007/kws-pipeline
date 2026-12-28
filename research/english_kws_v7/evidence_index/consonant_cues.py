"""Local waveform spectral cues for perturbation-controlled consonant research.

The supplied time is a weak event position, not a detected or validated phone.
No acoustic or model-based selection of the time position is performed.
"""
import numpy as np

def consonant_cues(wave, rate, center_s):
    """Return three fixed-window spectral measurements at a provided center.

    Requires 16 kHz mono samples. Energies use Hann power normalization;
    high-band power is referenced to whole-clip mean-square power. No label
    inference, and low-power windows are not dropped.
    """
    x=np.asarray(wave,dtype=np.float64)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or rate!=16000 or not np.isfinite(center_s):raise ValueError("invalid local waveform")
    ref=float(np.mean(x*x))
    if ref<=0:raise ValueError("silent clip")
    N=400;hop=160;nfft=512;win=np.hanning(N);freq=np.fft.rfftfreq(nfft,1/rate);scale=2/(nfft*np.sum(win**2));eps=ref*1e-10
    out=[]
    for k in (-1,0,1):
        center=int(round(center_s*rate))+k*hop;st=center-N//2;en=st+N
        if st<0 or en>len(x):return None
        frame=x[st:en];power=abs(np.fft.rfft(frame*win,n=nfft))**2*scale
        def band(a,b):return float(power[(freq>=a)&(freq<b)].sum())
        low,mid,high=band(80,500),band(500,3500),band(2000,7500)
        out.append(dict(offset_ms=k*10,nasal_ratio_db=float(10*np.log10((mid+eps)/(low+eps))),high_rel_db=float(10*np.log10((high+eps)/ref)),level_rel_db=float(10*np.log10((np.mean(frame*frame)+eps)/ref))))
    return out
