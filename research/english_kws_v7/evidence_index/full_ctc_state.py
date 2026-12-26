"""Exact full CTC per-label-position occupancy including edge blanks."""
import numpy as np

def full_label_states(logp,target):
    p=np.asarray(logp,dtype=float);y=np.asarray(target)
    if p.ndim!=2 or y.ndim!=1 or not len(y) or not np.issubdtype(y.dtype,np.integer) or np.any(y<=0) or np.any(y>=p.shape[1])or not np.isfinite(p).all()or not np.allclose(np.exp(p).sum(1),1,atol=1e-7,rtol=0):raise ValueError('invalid full path')
    T,C=p.shape
    if T<len(y)+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable path')
    lab=np.zeros(2*len(y)+1,dtype=int);lab[1::2]=y;S=len(lab)
    skip=np.zeros(S,bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),-np.inf);a[0,:2]=p[0,lab[:2]]
    for t in range(1,T):
        v=a[t-1];a[t]=p[t,lab]+np.logaddexp(np.logaddexp(v,np.r_[-np.inf,v[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,v[:-2]],-np.inf))
    mass=float(np.logaddexp(a[-1,-1],a[-1,-2]));b=np.full((T,S),-np.inf);b[-1,-2:]=0
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,lab];b[t]=np.logaddexp(np.logaddexp(v,np.r_[v[1:],-np.inf]),np.r_[np.where(skip[2:],v[2:],-np.inf),-np.inf,-np.inf])
    occ=np.exp(a+b-mass)
    if not np.allclose(occ.sum(1),1,atol=1e-7,rtol=0):raise ValueError('invalid state mass')
    return mass,occ[:,1::2]
