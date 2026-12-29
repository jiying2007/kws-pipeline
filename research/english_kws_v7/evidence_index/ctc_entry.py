"""Exact CTC first-entry timing for one reference-phone state."""
from __future__ import annotations
import numpy as np

def first_entry(log_probs, labels, position, blank=0):
    """Return (exact log mass, log mass entering label[position] at each frame).

    Entry counts transitions from a different state, not self-loop occupancy.
    Impossible entry times are -inf; no conditional distribution for no path.
    """
    lp=np.asarray(log_probs,dtype=np.float64)
    lab=tuple(labels)
    if lp.ndim!=2 or min(lp.shape)<1 or not isinstance(blank,int) or not 0<=blank<lp.shape[1] or np.isnan(lp).any() or np.isposinf(lp).any():
        raise ValueError("invalid log probabilities")
    if any(not isinstance(k,(int,np.integer)) or k==blank or not 0<=k<lp.shape[1] for k in lab) or type(position) is not int or not 0<=position<len(lab):
        raise ValueError("invalid labels/position")
    seq=[blank]
    for k in lab:seq.extend((k,blank))
    size=len(seq);target=2*position+1;T=len(lp)
    pred=[tuple([s]+([s-1] if s else [])+([s-2] if s>=2 and seq[s]!=blank and seq[s]!=seq[s-2] else [])) for s in range(size)]
    succ=[tuple(s for s in range(p,min(size,p+3)) if p in pred[s]) for p in range(size)]
    a=np.full((T,size),-np.inf);b=np.full_like(a,-np.inf)
    a[0,0]=lp[0,blank];a[0,1]=lp[0,seq[1]]
    for t in range(1,T):
        for s in range(size):a[t,s]=np.logaddexp.reduce(a[t-1,list(pred[s])])+lp[t,seq[s]]
    b[-1,-2:]=0
    for t in range(T-2,-1,-1):
        for s in range(size):b[t,s]=np.logaddexp.reduce([lp[t+1,seq[q]]+b[t+1,q] for q in succ[s]])
    out=np.full(T,-np.inf)
    if target==1:out[0]=a[0,1]+b[0,1]
    prev=[s for s in pred[target] if s!=target]
    for t in range(1,T):
        out[t]=np.logaddexp.reduce(a[t-1,prev])+lp[t,seq[target]]+b[t,target]
    return float(np.logaddexp.reduce(a[-1,-2:])),out
