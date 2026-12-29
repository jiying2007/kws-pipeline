"""Log-space CTC occupancy conditioned on full path or any valid prefix.

Open-prefix termination accepts every reachable state, including the empty
prefix. This never requires unseen suffix phones. The input must itself have
been inferred on precisely the visible PCM; this module cannot establish that.
"""
import numpy as np

def conditioned_occupancy(log_probs, tokens, *, open_prefix=False):
    lp=np.asarray(log_probs,dtype=np.float64)
    y=np.asarray(tokens)
    if lp.ndim!=2 or not len(lp) or lp.shape[1]<2 or not np.isfinite(lp).all():
        raise ValueError("invalid posterior")
    if y.ndim!=1 or not np.issubdtype(y.dtype,np.integer) or not len(y) or np.any((y<1)|(y>=lp.shape[1])):
        raise ValueError("invalid nonblank transcript")
    if np.max(np.abs(np.logaddexp.reduce(lp,axis=1)))>1e-4:
        raise ValueError("posterior must be log-normalized")
    t,c=lp.shape;z=np.zeros(2*len(y)+1,dtype=np.int64);z[1::2]=y;s=len(z)
    skip=np.zeros(s,bool);skip[2:]=(z[2:]!=0)&(z[2:]!=z[:-2])
    a=np.full((t,s),-np.inf);a[0,:2]=lp[0,z[:2]]
    for i in range(1,t):
        p=a[i-1];a[i]=p
        a[i,1:]=np.logaddexp(a[i,1:],p[:-1])
        a[i,2:]=np.logaddexp(a[i,2:],np.where(skip[2:],p[:-2],-np.inf))
        a[i]+=lp[i,z]
    terminal=np.ones(s,bool) if open_prefix else np.arange(s)>=s-2
    logz=float(np.logaddexp.reduce(a[-1,terminal]))
    if not np.isfinite(logz):
        return None, logz, None
    b=np.full((t,s),-np.inf);b[-1,terminal]=0.
    for i in range(t-2,-1,-1):
        q=b[i+1]+lp[i+1,z];b[i]=q
        b[i,:-1]=np.logaddexp(b[i,:-1],q[1:])
        b[i,:-2]=np.logaddexp(b[i,:-2],np.where(skip[2:],q[2:],-np.inf))
    occ=np.exp(a+b-logz)
    if np.max(np.abs(occ.sum(1)-1))>1e-7:
        raise ArithmeticError("occupancy normalization")
    gamma=np.zeros((t,c),np.float64)
    for i,label in enumerate(z):gamma[:,label]+=occ[:,i]
    end=np.zeros(len(y)+1,np.float64)
    for i in np.flatnonzero(terminal):end[(i+1)//2]+=np.exp(a[-1,i]-logz)
    return gamma,logz,end

def confidence_mix(log_probs, tokens, *, open_prefix=False, floor=0.01, saturation=0.1):
    """Blend constrained occupancy only for acoustically supported path sets.

    Probability thresholds are fixed in advance; impossible or low-likelihood
    path sets fall back to the original teacher, not a forced pseudo-label.
    """
    if not 0<=floor<saturation<=1:raise ValueError("confidence bounds")
    lp=np.asarray(log_probs,dtype=np.float64)
    gamma,logz,end=conditioned_occupancy(lp,tokens,open_prefix=open_prefix)
    p=0.0 if gamma is None else float(np.exp(min(0.,logz)))
    w=float(np.clip((p-floor)/(saturation-floor),0,1))
    raw=np.exp(lp)
    return raw if gamma is None else (1-w)*raw+w*gamma,p,w,end
