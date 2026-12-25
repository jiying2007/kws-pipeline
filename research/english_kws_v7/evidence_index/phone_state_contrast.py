"""Conditional endpoint CTC state occupancy and local two-phone contrast.

A declared path conditional posterior is weak alignment, not phonetic truth.
No inference-time teacher is required. Repeated phones retain separate states.
"""
import numpy as np

def endpoint_state(logp, target):
    p=np.asarray(logp,dtype=float); y=np.asarray(target)
    if (p.ndim!=2 or y.ndim!=1 or not len(y) or not np.issubdtype(y.dtype,np.integer)
        or np.any(y<=0) or np.any(y>=p.shape[1]) or not np.isfinite(p).all()
        or not np.allclose(np.exp(p).sum(1),1,atol=1e-7,rtol=0)):
        raise ValueError('invalid path/posterior')
    T,C=p.shape
    if T<len(y)+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable')
    lab=np.zeros(2*len(y)-1,dtype=int);lab[::2]=y;S=len(lab)
    skip=np.zeros(S,bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),-np.inf);a[0,0]=p[0,lab[0]]
    for t in range(1,T):
        z=a[t-1];one=np.full(S,-np.inf);one[1:]=z[:-1]
        two=np.full(S,-np.inf);two[2:]=z[:-2]
        a[t]=p[t,lab]+np.logaddexp(np.logaddexp(z,one),np.where(skip,two,-np.inf))
    mass=float(a[-1,-1]);b=np.full((T,S),-np.inf);b[-1,-1]=0
    for t in range(T-2,-1,-1):
        z=b[t+1]+p[t+1,lab];one=np.full(S,-np.inf);one[:-1]=z[1:]
        two=np.full(S,-np.inf);two[:-2]=np.where(skip[2:],z[2:],-np.inf)
        b[t]=np.logaddexp(np.logaddexp(z,one),two)
    occ=np.exp(a+b-mass)
    if not np.allclose(occ.sum(1),1,atol=1e-7,rtol=0):raise ValueError('invalid occupancy')
    return mass,occ[:,::2]

def single_phone_rival(query, full_paths, rival_paths):
    """Only exact same-length contexts with one changed query phone.
    Reject if any matched pair disagrees, or any declared path lacks a match."""
    q=tuple(query); found=set();matched_a=set();matched_b=set()
    if not q:return None
    for a in map(tuple,full_paths):
        starts=[i for i in range(len(a)-len(q)+1) if a[i:i+len(q)]==q]
        if len(starts)!=1:return None
        s=starts[0]
        for b in map(tuple,rival_paths):
            if len(a)!=len(b) or a[:s]!=b[:s] or a[s+len(q):]!=b[s+len(q):]:continue
            alt=b[s:s+len(q)];idx=[i for i,(x,y) in enumerate(zip(q,alt)) if x!=y]
            if len(idx)!=1:return None
            found.add((idx[0],alt));matched_a.add(a);matched_b.add(b)
    if len(found)!=1 or matched_a!=set(map(tuple,full_paths)) or matched_b!=set(map(tuple,rival_paths)):return None
    pos,other=next(iter(found));return pos,other

def state_pair_loss(logp, weights, correct, rival):
    """Normalized per-state binary phone loss; gradient in logit coordinates."""
    p=np.asarray(logp,dtype=float);w=np.asarray(weights,dtype=float)
    if (p.ndim!=2 or w.shape!=(len(p),) or not np.isfinite(p).all()
        or not np.isfinite(w).all() or np.any(w<0) or w.sum()<=0
        or not 0<correct<p.shape[1] or not 0<rival<p.shape[1] or correct==rival):
        raise ValueError('invalid local contrast')
    w=w/w.sum();d=p[:,rival]-p[:,correct]
    val=float(w@np.logaddexp(0,d));v=w*np.exp(-np.logaddexp(0,-d));g=np.zeros_like(p)
    g[:,correct]=-v;g[:,rival]=v
    return val,g
