"""Query-conditioned, occurrence-indexed cross-attention full-sequence matcher.
Speech frames are queries, contextual phone occurrences are keys.
No target audio, no product threshold. Exact duration-path mass normalized
against its neutral alignment topology, trained discriminatively on pairs.
"""
import numpy as np
from functools import lru_cache

def logsoftmax(x):
    z=x-x.max(-1,keepdims=True);return z-np.log(np.exp(z).sum(-1,keepdims=True))

def key_features(phones, classes=40, contextual=True):
    q=np.asarray(phones,int)
    if q.ndim!=1 or not len(q) or np.any(q<=0) or np.any(q>=classes):raise ValueError("bad phone path")
    e=np.eye(classes)
    # Zero means boundary marker; context never depends on acoustic label.
    parts=[e[q]]
    if contextual:parts.extend([e[np.r_[0,q[:-1]]],e[np.r_[q[1:],0]]])
    pos=(np.arange(len(q))+.5)/len(q)
    return np.concatenate(parts+[pos[:,None],(pos**2)[:,None]],1)

def alignment(logp):
    """Exact monotone paths over occurrence IDs 1..L with optional blank.
    Occurrences are distinguishable even when their acoustic phones repeat;
    this is not standard phone-label CTC. Return log mass and logits gradient.
    """
    p=np.asarray(logp,float)
    if p.ndim!=2 or p.shape[1]<2 or not np.isfinite(p).all():raise ValueError("bad emission")
    T,C=p.shape;L=C-1
    if T<L:return None
    z=np.zeros(2*L+1,int);z[1::2]=np.arange(1,L+1);S=len(z);skip=(z!=0)&(np.arange(S)>=2)
    a=np.full((T,S),-np.inf);a[0,:2]=p[0,z[:2]]
    for t in range(1,T):
        v=a[t-1];a[t]=p[t,z]+np.logaddexp(np.logaddexp(v,np.r_[-np.inf,v[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,v[:-2]],-np.inf))
    mass=np.logaddexp(a[-1,-1],a[-1,-2]);b=np.full((T,S),-np.inf);b[-1,-2:]=0
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,z]
        b[t]=np.logaddexp(np.logaddexp(v,np.r_[v[1:],-np.inf]),np.r_[np.where(skip[2:],v[2:],-np.inf),-np.inf,-np.inf])
    post=np.exp(a+b-mass);grad=-np.exp(p)
    for j,k in enumerate(z):grad[:,k]+=post[:,j]
    return float(mass),grad

@lru_cache(maxsize=4096)
def neutral(T,L):
    if T<L or L<1:raise ValueError("unreachable")
    return alignment(np.full((T,L+1),-np.log(L+1)))[0]

def score_grad(H,Q,W,bg):
    h=np.asarray(H,float);q=np.asarray(Q,float);w=np.asarray(W,float);b=np.asarray(bg,float)
    if h.ndim!=2 or q.ndim!=2 or w.shape!=(h.shape[1],q.shape[1]) or b.shape!=(h.shape[1],) or not all(np.isfinite(v).all()for v in (h,q,w,b)):raise ValueError("bad dimensions")
    if len(h)<len(q):return None
    # The audio query includes an independently learned background key.
    s=np.c_[h@b,h@w@q.T];lp=logsoftmax(s);mass,ds=alignment(lp)
    n=len(h);score=(mass-neutral(n,len(q)))/n
    ds=ds/n
    return score,h.T@ds[:,1:]@q,h.T@ds[:,0],ds[:,1:]@q@w.T+ds[:,0,None]*b

def batch_scores(H,Q,W,bg):
    """Streaming-ready window batch (each row is a completed causal window).
    Returns scores only; matches score_grad mathematically.
    """
    h=np.asarray(H,float);q=np.asarray(Q,float);w=np.asarray(W,float);b=np.asarray(bg,float)
    if h.ndim!=3 or q.ndim!=2 or w.shape!=(h.shape[2],q.shape[1])or b.shape!=(h.shape[2],)or not all(np.isfinite(v).all()for v in (h,q,w,b)):raise ValueError("bad dimensions")
    B,T,D=h.shape;L=len(q)
    if T<L:return np.full(B,-np.inf)
    lp=logsoftmax(np.concatenate([(h@b)[...,None],h@w@q.T],-1))
    z=np.zeros(2*L+1,int);z[1::2]=np.arange(1,L+1);S=len(z);skip=(z!=0)&(np.arange(S)>=2)
    prev=np.full((B,S),-np.inf);prev[:,0]=0
    for t in range(T):
        a=np.pad(prev[:,:-1],((0,0),(1,0)),constant_values=-np.inf)
        b0=np.where(skip,np.pad(prev[:,:-2],((0,0),(2,0)),constant_values=-np.inf),-np.inf)
        prev=np.logaddexp(np.logaddexp(prev,a),b0)+lp[:,t,z]
    return (np.logaddexp(prev[:,-1],prev[:,-2])-neutral(T,L))/T
