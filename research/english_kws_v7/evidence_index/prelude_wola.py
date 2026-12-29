"""Causal-availability 20/10 ms WOLA, stationary noise profile from a known past prelude.
Research front end; no target labels, no oracle clean in enhancement.
"""
import numpy as np
N=320;H=160;FFT=512
W=np.sqrt(.5-.5*np.cos(2*np.pi*np.arange(N)/N))
def valid_length(n):
    if type(n) is not int or n<2*H:raise ValueError('visible samples')
    return (n//H-1)*H
def enhance(x,noise_samples=12800,mode='mild'):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=1 or not np.isfinite(x).all() or type(noise_samples) is not int or noise_samples<2*N or noise_samples>len(x) or mode not in ('mild','unity'):
        raise ValueError('input contract')
    # Train-free profile frozen after completed frames wholly inside designated past prelude.
    pre=[np.abs(np.fft.rfft(x[i:i+N]*W,n=FFT))**2 for i in range(0,noise_samples-N+1,H)]
    noise=np.maximum(np.mean(pre,axis=0),1e-12)
    out=np.zeros(len(x)+H);prev=np.ones(FFT//2+1)
    # During prelude, unity; after prelude, no data beyond a frame's physical end.
    for i in range(-H,len(x)-N+1,H):
        v=np.zeros(N);lo=max(i,0);v[lo-i:]=x[lo:i+N]
        z=np.fft.rfft(v*W,n=FFT)
        if mode=='mild' and i+N>noise_samples:
            power=np.abs(z)**2
            # stationary prelude noise; fixed mild amplitude floor; no adaptive lookahead.
            g=np.sqrt(np.maximum(.35**2,1-noise/np.maximum(power,1e-12)))
            prev=.65*prev+.35*g;z*=prev
        out[i+H:i+H+N]+=np.fft.irfft(z,n=FFT)[:N]*W
    return out[H:H+valid_length(len(x))]
def available_sample(stop):
    if type(stop) is not int or stop<=0:raise ValueError('stop')
    return ((stop+H-1)//H+1)*H
