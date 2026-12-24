"""Deterministic monotone training-time alignment, no inference source ID."""
import numpy as np

def monotone_path(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or min(a.shape)<1 or min(b.shape)<1 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError("invalid embeddings")
    na=np.linalg.norm(a,axis=1); nb=np.linalg.norm(b,axis=1)
    if np.any(na<=0) or np.any(nb<=0): raise ValueError("zero norm")
    c=1-np.clip((a/na[:,None])@(b/nb[:,None]).T,-1,1)
    n,m=c.shape; d=np.full((n+1,m+1),np.inf); k=np.zeros((n+1,m+1),int); parent=np.zeros((n+1,m+1,2),int); d[0,0]=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            u,v=min(((i-1,j-1),(i-1,j),(i,j-1)),key=lambda p:(d[p],k[p]))
            d[i,j]=d[u,v]+c[i-1,j-1]; k[i,j]=k[u,v]+1; parent[i,j]=(u,v)
    path=[]; i,j=n,m
    while i and j:
        path.append((i-1,j-1)); i,j=parent[i,j]
    if i or j: raise ValueError("incomplete path")
    return np.asarray(path[::-1],dtype=np.int64)

def proportional_path(n,m):
    if not isinstance(n,int) or not isinstance(m,int) or min(n,m)<1: raise ValueError("invalid lengths")
    t=np.arange(max(n,m))
    return np.stack((t*(n-1)//max(1,len(t)-1),t*(m-1)//max(1,len(t)-1)),axis=1)

def balanced_weights(path,n,m):
    p=np.asarray(path)
    if p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind not in 'iu' or len(p)<1 or min(n,m)<1 or np.any(p<0) or np.any(p[:,0]>=n) or np.any(p[:,1]>=m): raise ValueError("invalid path")
    if tuple(p[0])!=(0,0) or tuple(p[-1])!=(n-1,m-1) or np.any(np.diff(p,axis=0)<0) or np.any(np.diff(p,axis=0)>1) or np.any(np.sum(np.diff(p,axis=0),axis=1)==0): raise ValueError("nonmonotone path")
    a=np.bincount(p[:,0],minlength=n); b=np.bincount(p[:,1],minlength=m)
    if np.any(a==0) or np.any(b==0): raise ValueError("uncovered frames")
    return .5/(n*a[p[:,0]])+.5/(m*b[p[:,1]])
