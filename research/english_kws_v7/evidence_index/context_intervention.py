"""Paired source-encoder feature interventions for synthetic speech research.

The caller supplies equal-length contextual token embeddings and matching token
layout. Replacing a token representation does not establish a phonetic label;
the downstream contextual decoder may affect every waveform interval.
"""
import numpy as np

def swap_context(a,b,indices):
    """Return a with selected token columns from b, and its complementary swap."""
    x=np.asarray(a);y=np.asarray(b);i=np.asarray(indices)
    if x.ndim!=3 or x.shape!=y.shape or min(x.shape)<1 or x.dtype!=y.dtype or not np.issubdtype(x.dtype,np.floating) or not np.isfinite(x).all() or not np.isfinite(y).all() or i.ndim!=1 or i.dtype.kind not in 'iu' or not len(i) or len(set(i.tolist()))!=len(i) or np.any(i<0) or np.any(i>=x.shape[-1]):
        raise ValueError('invalid contextual token intervention')
    mask=np.zeros(x.shape[-1],bool);mask[i]=True
    if mask.all():raise ValueError('intervention must retain complementary tokens')
    return np.where(mask[None,None,:],y,x),np.where(mask[None,None,:],x,y)

def energy_partition(a,b,indices):
    """Squared encoder representation change on selected and other columns."""
    x=np.asarray(a,dtype=float);y=np.asarray(b,dtype=float)
    swap_context(x,y,indices)
    d=np.sum((x-y)**2,axis=(0,1));i=np.asarray(indices,int)
    total=float(d.sum());part=float(d[i].sum())
    return dict(total=total,selected=part,complement=total-part,fraction=None if total==0 else part/total)
