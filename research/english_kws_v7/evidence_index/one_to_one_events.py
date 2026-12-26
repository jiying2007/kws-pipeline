"""Exact ordered one-to-one event matcher for equal-width timing windows.
Priority: maximize cardinality, then minimize absolute total time error.
No evaluation interval or threshold tuning. Reference centers may be proxies.
"""
import numpy as np

def match(events,centers,early,late):
    e=np.asarray(events,float);c=np.asarray(centers,float)
    if e.ndim!=1 or c.ndim!=1 or not np.isfinite(e).all() or not np.isfinite(c).all() or np.any(np.diff(e)<0) or np.any(np.diff(c)<0) or not np.isfinite([early,late]).all() or min(early,late)<0:
        raise ValueError('invalid sorted events, centers or tolerance')
    n,m=len(e),len(c);best=[[None]*(m+1)for _ in range(n+1)]
    best[0][0]=(0,0.,())
    def push(i,j,v):
        old=best[i][j]
        if old is None or (v[0],v[1])>(old[0],old[1]):best[i][j]=v
    for i in range(n+1):
        for j in range(m+1):
            v=best[i][j]
            if v is None:continue
            if i<n:push(i+1,j,v)
            if j<m:push(i,j+1,v)
            if i<n and j<m and c[j]-early<=e[i]<=c[j]+late:
                push(i+1,j+1,(v[0]+1,v[1]-abs(e[i]-c[j]),v[2]+((i,j),)))
    pairs=best[n][m][2]
    return dict(pairs=list(pairs),unmatched_events=sorted(set(range(n))-{i for i,j in pairs}),missed_refs=sorted(set(range(m))-{j for i,j in pairs}))

def cooldown(events,samples):
    e=np.asarray(events)
    if e.ndim!=1 or not np.isfinite(e).all()or np.any(np.diff(e)<0)or not np.isfinite(samples)or samples<0:
        raise ValueError('invalid cooldown')
    keep=[]
    for i,t in enumerate(e):
        if not keep or t-e[keep[-1]]>=samples:keep.append(i)
    return np.asarray(keep,int)
