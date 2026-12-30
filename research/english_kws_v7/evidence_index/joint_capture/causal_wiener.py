"""Fixed WOLA decision-directed Wiener pilot; no user-specific data or learned weights.
One 10-ms hop latency after block end. No right pad or whole-stream normalization."""
import numpy as np
W=320;H=160
WIN=np.sin(np.pi*(np.arange(W)+.5)/W)
def enhance(x,mode='candidate',noise=None):
    x=np.asarray(x,np.float64)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all() or mode not in ('bypass','candidate','oracle_psd'):raise ValueError('invalid input')
    if mode=='oracle_psd':
        noise=np.asarray(noise,np.float64)
        if noise.shape!=x.shape or not np.isfinite(noise).all():raise ValueError('invalid oracle')
    elif noise is not None:raise ValueError('no oracle in candidate')
    y=np.zeros(len(x)+H);norm=np.zeros_like(y);pad=np.pad(x,(H,0));pn=np.pad(noise,(H,0))if noise is not None else None
    smooth=None;psd=None;prev_gain=None;prev_gamma=None;minbuf=np.empty((100,W//2+1));nframe=0
    for s in range(0,len(pad)-W+1,H):
        Y=np.fft.rfft(pad[s:s+W]*WIN);power=np.abs(Y)**2
        if smooth is None:
            smooth=power.copy();psd=power.copy();prev_gain=np.ones_like(power);prev_gamma=np.ones_like(power)
        smooth=.8*smooth+.2*power
        minbuf[nframe%100]=smooth;nframe+=1
        if mode=='oracle_psd':
            v=np.abs(np.fft.rfft(pn[s:s+W]*WIN))**2;psd=v if nframe==1 else .8*psd+.2*v
        elif mode=='candidate':
            mn=np.maximum(np.min(minbuf[:min(nframe,100)],axis=0),1e-6)
            prob=np.clip((smooth/mn-1.5)/3.,0.,1.);alpha=.80+.195*prob
            psd=alpha*psd+(1-alpha)*power
        gamma=power/np.maximum(psd,1e-6)
        xi=.90*prev_gain**2*prev_gamma+.10*np.maximum(gamma-1.,0.)
        gain=np.clip(xi/(1.+xi),.15,1.)
        if mode=='bypass':gain=np.ones_like(gain)
        prev_gain=gain;prev_gamma=gamma
        block=np.fft.irfft(Y*gain,n=W)*WIN
        y[s:s+W]+=block;norm[s:s+W]+=WIN**2
    # No trailing synthetic input. All completed output hops are physically available
    # only after the following H input samples have arrived.
    n=max(0,(len(x)-H)//H*H);a=y[H:H+n]/np.maximum(norm[H:H+n],1e-12)
    if not np.isfinite(a).all():raise ValueError('nonfinite output')
    return a
