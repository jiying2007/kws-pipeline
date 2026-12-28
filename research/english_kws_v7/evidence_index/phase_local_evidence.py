"""Nominal-clock phase evidence diagnostic; no frame is not phoneme absence."""
import numpy as np

def select_interval(logp,centers,start,end,target,foil):
    p=np.asarray(logp);c=np.asarray(centers)
    if p.ndim!=2 or c.shape!=(len(p),) or not np.isfinite(p).all() or not np.all(np.diff(c)>0):
        raise ValueError("bad posterior or clock")
    if start>=end or target==foil or not 0<=min(target,foil)<=max(target,foil)<p.shape[1]:
        raise ValueError("bad interval or labels")
    k=(c>=start)&(c<=end)
    if not k.any():return dict(frames=0,strict=None,relative=None,peak=None,margin=None)
    z=p[k];j=int(np.argmax(z[:,target]));m=float(np.max(z[:,target])-np.max(z[:,foil]));peak=float(np.exp(z[j,target]))
    return dict(frames=int(k.sum()),strict=m>.1 and peak>=.30 and int(np.argmax(z[j]))==target,relative=m>.1,peak=peak,margin=m)

def phase_consensus(evidence,key,required):
    """Use a fixed count of distinct phase votes; never condition a denominator on successes."""
    if key not in ('relative','strict') or not 1<=required<=len(evidence):
        raise ValueError("invalid criterion")
    v=[x[key] for x in evidence]
    if any(x is not None and type(x) is not bool for x in v):
        raise ValueError("invalid evidence")
    supported=sum(x is True for x in v)
    observed=sum(x is not None for x in v)
    return dict(eligible=observed>=required,observed=observed,supported=supported,passes=supported>=required)
