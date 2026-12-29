"""Query-conditioned score normalization using a frozen, disjoint negative cohort.
Reference is fitted before evaluation; grouping by independent flow prevents
duplicate overlapping ticks counting as independent negative observations.
"""
import numpy as np
def flow_maxima(scores,flows,valid=None):
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim!=2 or len(x)!=len(flows)or not len(x)or not np.isfinite(x).all()or np.any(x<0):raise ValueError('invalid cohort scores')
    v=np.ones(x.shape,bool)if valid is None else np.asarray(valid,bool)
    if v.shape!=x.shape:raise ValueError('invalid cohort eligibility')
    keys=list(dict.fromkeys(flows));out=np.full((len(keys),x.shape[1]),np.nan);ix={k:i for i,k in enumerate(keys)}
    for row,k,eligible in zip(x,flows,v):
        j=ix[k];out[j,eligible]=np.fmax(out[j,eligible],row[eligible])
    return keys,out
def fit_scale(maxima,quantile=.95,floor=1e-8,min_count=24):
    a=np.asarray(maxima,dtype=np.float64)
    if a.ndim!=2 or not 0<quantile<=1 or not np.isfinite(floor)or floor<=0 or type(min_count)is not int or min_count<1 or np.isinf(a).any()or np.any(a[np.isfinite(a)]<0):raise ValueError('invalid cohort scale')
    n=np.sum(np.isfinite(a),axis=0)
    if np.any(n<min_count):raise ValueError('insufficient independent cohort')
    return np.maximum(np.nanquantile(a,quantile,axis=0),floor),n
def normalize(scores,scale,cap=1e8):
    x=np.asarray(scores,dtype=np.float64);b=np.asarray(scale,dtype=np.float64)
    if x.ndim<1 or b.ndim!=1 or x.shape[-1]!=len(b) or not np.isfinite(x).all()or np.any(x<0)or not np.isfinite(b).all()or np.any(b<=0)or not np.isfinite(cap)or cap<=0:raise ValueError('invalid normalized score')
    return np.minimum(x/b,cap)
def pair_winners(scores):
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim<1 or x.shape[-1]%2 or not np.isfinite(x).all()or np.any(x<0):raise ValueError('invalid paired score')
    y=x.copy();a=x[...,0::2];b=x[...,1::2];y[...,0::2]=np.where(a>b,a,0);y[...,1::2]=np.where(b>a,b,0);return y
def guarded_pair_winners(scores,relative_tie=1e-4):
    """Numerical abstention for near-tied competitors; not a calibrated threshold."""
    x=np.asarray(scores,dtype=np.float64)
    if not np.isfinite(relative_tie)or not 0<=relative_tie<1:raise ValueError('invalid tie margin')
    y=pair_winners(x);a=x[...,0::2];b=x[...,1::2]
    tie=np.abs(a-b)<=relative_tie*np.maximum(a,b)
    y[...,0::2]=np.where(tie,0,y[...,0::2]);y[...,1::2]=np.where(tie,0,y[...,1::2]);return y
def geometric_shrink(maxima,floor=1e-12):
    """Halfway shrink per-query maxima toward common median in log space."""
    x=np.asarray(maxima,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(floor)or floor<=0 or np.isinf(x).any()or np.any(x[np.isfinite(x)]<0)or np.any(~np.isfinite(x).any(axis=0)):raise ValueError('invalid cohort maxima')
    m=np.maximum(np.nanmax(x,axis=0),floor);g=max(float(np.median(m)),floor)
    return np.sqrt(m*g)
