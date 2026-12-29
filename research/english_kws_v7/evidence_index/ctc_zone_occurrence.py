"""Mass of a literal CTC occurrence whose token emissions all lie in [start, stop).

The underlying per-frame path distribution is unchanged. Reset only the query
automaton at entry, not the previous raw CTC label. This is a posterior-index
diagnostic, not an acoustic localization or causal feature support guarantee.
"""
import numpy as np
from ctc_occurrence import automaton

def zone_occurrence(logp,query,start,stop):
    x=np.asarray(logp,float)
    if x.ndim!=2 or x.shape[1]<2 or not np.isfinite(x).all():raise ValueError("invalid emissions")
    if not isinstance(start,(int,np.integer)) or not isinstance(stop,(int,np.integer)) or not 0<=start<=stop<=len(x):raise ValueError("invalid zone")
    C=x.shape[1];dest=automaton([query],C);S=len(dest)
    if start==stop:return 0.
    z=x[max(0,start-1):stop];z=np.exp(z-z.max(1,keepdims=True));z/=z.sum(1,keepdims=True)
    D=np.zeros((S,C))
    if start:
        D[0]=z[0];z=z[1:]
    else:D[0,0]=1.
    A=0.;col=np.broadcast_to(np.arange(1,C)[None,:],dest.shape)
    for row in z:
        total=D.sum(1);n=np.zeros((S+1,C));n[:S,0]=total*row[0];n[:S,1:]=D[:,1:]*row[1:]
        delta=np.maximum(total[:,None]-D[:,1:],0)*row[None,1:]
        np.add.at(n,(dest.ravel(),col.ravel()),delta.ravel())
        A+=n[S].sum();D=n[:S]
    if abs(A+D.sum()-1)>1e-9:raise ValueError("mass conservation")
    return float(np.clip(A,0,1))
