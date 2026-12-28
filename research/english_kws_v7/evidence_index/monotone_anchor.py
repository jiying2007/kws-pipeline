"""Ordered maximum-score alignment with optional silence states.
Scores need not be probability masses. Returns one best frame per label instance;
this is conditional alignment, not a claim of independent phone truth.
"""
import numpy as np
def monotone_anchors(scores,labels):
    p=np.asarray(scores,dtype=float);y=np.asarray(labels,dtype=int)
    if p.ndim!=2 or y.ndim!=1 or not len(y) or np.any(y<=0) or np.any(y>=p.shape[1]) or not np.isfinite(p).all():raise ValueError('bad scores')
    T,C=p.shape;N=len(y)
    if T<N+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable')
    l=np.zeros(2*N+1,dtype=int);l[1::2]=y;S=len(l)
    d=np.full((T,S),-np.inf);bp=np.full((T,S),-1,np.int32);d[0,:2]=p[0,l[:2]]
    for t in range(1,T):
        for s,k in enumerate(l):
            prev=[s]
            if s:prev.append(s-1)
            if s>=2 and k and k!=l[s-2]:prev.append(s-2)
            j=max(prev,key=lambda j:d[t-1,j]);d[t,s]=d[t-1,j]+p[t,k];bp[t,s]=j
    s=int(S-1 if d[-1,-1]>=d[-1,-2] else S-2)
    if not np.isfinite(d[-1,s]):raise ValueError('unreachable')
    path=np.empty(T,np.int32);path[-1]=s
    for t in range(T-1,0,-1):s=int(bp[t,s]);path[t-1]=s
    out=[]
    for j,k in enumerate(y):
        idx=np.flatnonzero(path==2*j+1)
        if len(idx)==0:raise ValueError('missing instance')
        out.append(int(idx[np.argmax(p[idx,k])]))
    return np.array(out),path
