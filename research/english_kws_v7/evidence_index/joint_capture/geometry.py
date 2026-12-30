import numpy as np
def delay(x,d):
    i=int(np.floor(d+.5)); frac=d-i
    if abs(frac)<1e-12:v=np.asarray(x).copy()
    else:
        k=np.arange(-24,25);r=np.sinc(k-frac)*np.hanning(len(k));r/=r.sum()
        v=np.convolve(x,r,'same')
    y=np.zeros_like(v)
    if i>0:y[i:]=v[:-i]
    elif i<0:y[:i]=v[-i:]
    else:y=v
    return y
