"""Order-preserving maximum-cardinality temporal event matching."""
import numpy as np

def match_events(reference, detected, tolerance):
    """Return matched index pairs, maximizing cardinality then minimizing error.

    Inputs must be strictly ordered finite time sequences; never reuse events.
    Unknown/unannotated events remain unmatched rather than asserted false.
    """
    r=np.asarray(reference,dtype=np.float64);d=np.asarray(detected,dtype=np.float64)
    if (r.ndim!=1 or d.ndim!=1 or not np.isfinite(r).all() or not np.isfinite(d).all()
        or np.any(np.diff(r)<=0) or np.any(np.diff(d)<=0) or not np.isfinite(tolerance) or tolerance<0):
        raise ValueError("invalid event time sequence")
    N,M=len(r),len(d);counts=np.zeros((N+1,M+1),np.int32);cost=np.zeros((N+1,M+1));trace=np.zeros((N+1,M+1),np.uint8)
    trace[1:,0]=1;trace[0,1:]=2
    for i in range(1,N+1):
        for j in range(1,M+1):
            options=[(int(counts[i-1,j]),float(cost[i-1,j]),1),(int(counts[i,j-1]),float(cost[i,j-1]),2)]
            error=abs(r[i-1]-d[j-1])
            if error<=tolerance:options.append((int(counts[i-1,j-1])+1,float(cost[i-1,j-1])+error,3))
            a,b,c=max(options,key=lambda q:(q[0],-q[1],q[2]));counts[i,j]=a;cost[i,j]=b;trace[i,j]=c
    i,j=N,M;out=[]
    while i or j:
        k=trace[i,j]
        if k==3:out.append((i-1,j-1));i-=1;j-=1
        elif k==1:i-=1
        elif k==2:j-=1
        else:raise RuntimeError("invalid traceback")
    return out[::-1]
