"""Dense phone posterior open/conditional segmental readback (no CTC blank).

No text is supplied to open_decode. Each selected label must persist for its
fixed minimum duration. Conditional score is Viterbi, not probability or
pronunciation truth. Optional positions may be skipped; all others must occur.
"""
from __future__ import annotations
import numpy as np

def _input(logp,mins):
    lp=np.asarray(logp,dtype=np.float64);m=np.asarray(mins)
    if lp.ndim!=2 or min(lp.shape)<1 or m.shape!=(lp.shape[1],) or not np.issubdtype(m.dtype,np.integer) or np.any(m<1) or not np.isfinite(lp).all():raise ValueError("invalid dense scores or durations")
    return lp,m

def open_decode(logp,mins):
    lp,m=_input(logp,mins);T,C=lp.shape
    cum=np.vstack([np.zeros((1,C)),np.cumsum(lp,axis=0)])
    score=np.full((T+1,C),-np.inf);start=np.full((T+1,C),-1,np.int32);pred=start.copy()
    best=np.full(C,-np.inf);bs=np.full(C,-1,np.int32);bp=bs.copy()
    first=np.full(T+1,-np.inf);second=first.copy();arg=np.full(T+1,-1,np.int32);arg2=arg.copy()
    for t in range(1,T+1):
        for dur in np.unique(m):
            k=t-int(dur)
            if k<0:continue
            ix=np.flatnonzero(m==dur)
            if k==0:v=-cum[k,ix];prev=np.full(len(ix),-1)
            else:
                v=np.where(arg[k]==ix,second[k],first[k])-cum[k,ix]
                prev=np.where(arg[k]==ix,arg2[k],arg[k])
            use=v>best[ix];sel=ix[use];best[sel]=v[use];bs[sel]=k;bp[sel]=prev[use]
        score[t]=best+cum[t];start[t]=bs;pred[t]=bp
        a=int(np.argmax(score[t]));arg[t]=a;first[t]=score[t,a]
        if C>1:
            q=score[t].copy();q[a]=-np.inf;b=int(np.argmax(q));arg2[t]=b;second[t]=q[b]
    c=int(np.argmax(score[T]));val=float(score[T,c])
    if not np.isfinite(val):raise ValueError("no open path")
    t=T;segments=[]
    while t:
        a=int(start[t,c]);prev=int(pred[t,c])
        if not 0<=a<t or t-a<int(m[c]):raise ValueError("bad backtrace")
        segments.append((c,a,t));t=a;c=prev
        if t and c<0:raise ValueError("bad predecessor")
    return list(reversed(segments)),val

def conditional_score(logp,mins,positions,optional=()):
    """Best full-coverage segmentation against fixed ordered allowed labels."""
    lp,m=_input(logp,mins);T,C=lp.shape
    if not positions:raise ValueError("empty positions")
    opt=set(optional)
    if any(not isinstance(i,int) or i<0 or i>=len(positions) for i in opt):raise ValueError("bad optional index")
    cum=np.vstack([np.zeros((1,C)),np.cumsum(lp,axis=0)])
    before=np.full(T+1,-np.inf);before[0]=0.
    for j,labels in enumerate(positions):
        if not labels or any(not isinstance(c,(int,np.integer)) or not 0<=c<C for c in labels) or len(set(labels))!=len(labels):raise ValueError("bad labels")
        after=before.copy() if j in opt else np.full(T+1,-np.inf)
        for c in labels:
            d=int(m[c])
            if d>T:continue
            base=np.maximum.accumulate(before[:T+1-d]-cum[:T+1-d,c])
            after[d:]=np.maximum(after[d:],base+cum[d:,c])
        before=after
    return float(before[T])
