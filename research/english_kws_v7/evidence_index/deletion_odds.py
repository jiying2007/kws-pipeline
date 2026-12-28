"""Exact same-window CTC full-vs-one-deletion conditional odds.
Neither length-normalized score nor closed-path evidence is an absolute
probability of a word in open speech. Unreachable full path is ineligible.
"""
import numpy as np
def batch_mass(x,query):
    x=np.asarray(x,float);q=np.asarray(query,int)
    if x.ndim!=3 or not np.isfinite(x).all() or np.any(q<=0) or np.any(q>=x.shape[2]):raise ValueError("bad CTC input")
    B,T,C=x.shape
    if not len(q):return x[:,:,0].sum(1)
    if T<len(q)+np.count_nonzero(q[1:]==q[:-1]):return np.full(B,-np.inf)
    z=np.zeros(2*len(q)+1,int);z[1::2]=q;S=len(z);prev=np.full((B,S),-np.inf);prev[:,0]=0
    skip=(z!=0)&(np.arange(S)>=2)&(z!=np.roll(z,2))
    for t in range(T):
        a=np.pad(prev[:,:-1],((0,0),(1,0)),constant_values=-np.inf)
        b=np.where(skip,np.pad(prev[:,:-2],((0,0),(2,0)),constant_values=-np.inf),-np.inf)
        prev=np.logaddexp(np.logaddexp(prev,a),b)+x[:,t,z]
    return np.logaddexp(prev[:,-1],prev[:,-2])
def deletion_features(x,query):
    q=tuple(query)
    if not q:raise ValueError("empty query")
    base=batch_mass(x,q)
    if not np.isfinite(base).all():return None
    alt=sorted(set(q[:i]+q[i+1:] for i in range(len(q))))
    masses=np.stack([batch_mass(x,y)for y in alt],1)
    odds=base[:,None]-masses
    # Critical difference is the worst-supported single deletion, not average.
    return np.stack([base/x.shape[1],odds.min(1),odds.mean(1),base-np.logaddexp.reduce(masses,1)],1)
def contrast_loss(logp,query,idx,present,ctc):
    p=np.asarray(logp,float);q=tuple(query)
    if len(q)<2 or not 0<=idx<len(q):raise ValueError("bad deletion position")
    short=q[:idx]+q[idx+1:]
    af,gf=ctc(p,q);ad,gd=ctc(p,short)
    s=ad-af;y=1. if present else -1.
    de=-y/(1+np.exp(np.clip(y*s,-60,60)))
    return float(np.logaddexp(0,-y*s)),de*(gd-gf),float(s)
