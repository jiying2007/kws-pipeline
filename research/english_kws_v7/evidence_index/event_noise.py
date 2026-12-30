"""Deterministic artificial noise (no human recordings), same-scale clean/noise before crop."""
import numpy as np
from scipy.signal import butter,sosfilt,lfilter
def variants(pcm,start,end,seed,hold=False):
    x=np.asarray(pcm,np.float64)
    if x.ndim!=1 or not 0<=start<end<=len(x):raise ValueError('bad renderer interval')
    rng=np.random.default_rng(seed);n=len(x);t=np.arange(n)/16000
    a=rng.standard_normal(n);b=rng.standard_normal(n)
    if hold:
        # Distinct nonstationary two-band machine-like noise, no sampled audio.
        u=sosfilt(butter(2,[180,900],btype='bandpass',fs=16000,output='sos'),a)
        v=sosfilt(butter(2,[1500,5400],btype='bandpass',fs=16000,output='sos'),b)
        noises=[('hold',u*(.6+.4*np.sin(2*np.pi*1.7*t)**2)+.6*v*(.5+.5*np.sin(2*np.pi*3.1*t+.7)**2),10.)]
    else:
        # New independent broadband colored and speech-band filtered noise.
        u=lfilter([1.],[1.,-.65],a)
        v=sosfilt(butter(3,[500,5000],btype='bandpass',fs=16000,output='sos'),b)
        noises=[('noise1',u,10.),('noise2',v,15.)]
    y={'clean':x};receipts={}
    for k,w,snr in noises:
        rms=float(np.sqrt(np.mean(x[start:end]**2)));nr=float(np.sqrt(np.mean(w[start:end]**2)))
        if not rms>0 or not nr>0:raise ValueError('degenerate signal')
        gain=rms/nr*10**(-snr/20);y[k]=x+gain*w
        receipts[k]=dict(snr_db=snr,seed=int(seed),noise_rms_before=nr,gain=gain)
    scale=min(1.,32760/max(1.,max(float(np.max(np.abs(v)))for v in y.values())))
    out={k:np.clip(np.rint(v*scale),-32768,32767).astype(np.int16)for k,v in y.items()}
    return out,dict(scale=scale,noises=receipts)
