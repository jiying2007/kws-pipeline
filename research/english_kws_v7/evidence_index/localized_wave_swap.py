"""Equal-clock waveform counterfactual; no phoneme truth asserted by a splice."""
import numpy as np

def swap_region(base,donor,start,end,fade):
    a=np.asarray(base);b=np.asarray(donor)
    if a.ndim!=1 or b.shape!=a.shape or a.dtype!=np.int16 or b.dtype!=np.int16:raise ValueError('same int16 mono clock required')
    if any(type(x)is not int for x in (start,end,fade))or not 0<=start<end<=len(a)or fade<0 or 2*fade>end-start:raise ValueError('invalid region')
    w=np.ones(end-start,dtype=float)
    if fade:
        t=np.linspace(0.,1.,fade,endpoint=True);w[:fade]=t;w[-fade:]=t[::-1]
    out=a.copy();out[start:end]=np.rint((1.-w)*a[start:end].astype(float)+w*b[start:end].astype(float)).astype(np.int16)
    return out

def adjacent_control(start,end,length):
    """Same non-overlapping interval, choosing the larger available side."""
    if not 0<=start<end<=length:raise ValueError('invalid region')
    n=end-start;before=start;after=length-end
    if max(before,after)<n:raise ValueError('no matched control')
    return (end,end+n)if after>before else(start-n,start)

def localization_energy(a,b,start,end):
    a=np.asarray(a);b=np.asarray(b)
    if a.ndim!=1 or b.shape!=a.shape or not 0<=start<end<=len(a):raise ValueError('different clocks or invalid interval')
    d=(a.astype(float)-b.astype(float))**2;inside=float(d[start:end].sum());all_=float(d.sum())
    return dict(local=inside,total=all_,fraction=inside/all_ if all_>0 else 0.,duration_fraction=(end-start)/len(a))
