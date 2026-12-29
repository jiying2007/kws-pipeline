"""Exact mutually exclusive literal-CTC occurrence buckets for one visible span.

Neither/A-only/B-only/both are model posterior events, not calibrated labels.
The two query occurrences may overlap in time. Do not normalize by A+B.
"""
import numpy as np
from ctc_occurrence import automaton

def partition(logp, a, b):
    x=np.asarray(logp,dtype=np.float64)
    if x.ndim!=2 or x.shape[0]==0 or x.shape[1]<2 or not np.isfinite(x).all():
        raise ValueError("invalid emissions")
    C0=x.shape[1]
    for q in (a,b):
        if not q or any(not isinstance(k,(int,np.integer)) or not 0<k<C0 for k in q):
            raise ValueError("invalid query")
    tokens=sorted(set(a)|set(b));mp={k:i+1 for i,k in enumerate(tokens)}
    C=len(tokens)+2
    def trans(q):
        y=automaton([tuple(mp[k]for k in q)],C)
        return np.vstack((y,np.full((1,C-1),len(y),dtype=np.int64)))
    A,B=trans(a),trans(b);na,nb=len(A),len(B);S=na*nb
    dest=(A[:,None,:]*nb+B[None,:,:]).reshape(S,C-1)
    # Outside-query symbols reset both partial prefixes. Merging them is exact:
    # repeated outside symbols cannot create or extend a literal prefix.
    p=np.exp(x-x.max(axis=1,keepdims=True));p/=p.sum(axis=1,keepdims=True)
    other=[k for k in range(1,C0)if k not in mp]
    p=np.column_stack((p[:,0],p[:,tokens],p[:,other].sum(axis=1)))
    D=np.zeros((S,C),dtype=np.float64);D[0,0]=1
    col=np.broadcast_to(np.arange(1,C),dest.shape)
    for row in p:
        total=D.sum(axis=1);n=np.zeros_like(D)
        n[:,0]=total*row[0];n[:,1:]=D[:,1:]*row[1:]
        # Sum the other previous-symbol states explicitly; subtraction may
        # lose a tiny but real alternative when one state dominates.
        delta=np.empty((S,C-1),dtype=np.float64)
        for k in range(1,C):
            delta[:,k-1]=(D[:,:k].sum(axis=1)+D[:,k+1:].sum(axis=1))*row[k]
        np.add.at(n,(dest.ravel(),col.ravel()),delta.ravel())
        D=n
    z=D.sum(1).reshape(na,nb)
    out=np.array([z[:-1,:-1].sum(),z[-1,:-1].sum(),z[:-1,-1].sum(),z[-1,-1]])
    if abs(out.sum()-1)>1e-9 or np.any(out<0):raise ValueError("partition conservation")
    return out
