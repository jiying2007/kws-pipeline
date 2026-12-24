"""Fixed reference-free cosine DTW diagnostic on preexisting embeddings."""
import numpy as np

def cosine_dtw(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or min(a.shape)<1 or min(b.shape)<1 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("invalid embeddings")
    na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1)
    if np.any(na<=0) or np.any(nb<=0):raise ValueError("zero frame norm")
    cost=1-np.clip((a/na[:,None])@(b/nb[:,None]).T,-1,1)
    n,m=cost.shape;d=np.full((n+1,m+1),np.inf);k=np.zeros((n+1,m+1),dtype=np.int64);d[0,0]=0
    for i in range(1,n+1):
        for j in range(1,m+1):
            # minimum accumulated cost, ties prefer shorter path then diagonal
            u,v=min([(i-1,j-1),(i-1,j),(i,j-1)],key=lambda p:(d[p],k[p]))
            d[i,j]=d[u,v]+cost[i-1,j-1];k[i,j]=k[u,v]+1
    return float(d[n,m]/k[n,m])

def retrieval_ranks(distances):
    d=np.asarray(distances,dtype=np.float64)
    if d.ndim!=2 or min(d.shape)<1 or d.shape[0]!=d.shape[1] or not np.isfinite(d).all():raise ValueError("square same-pair distances required")
    # Ties count conservatively against the intended pair.
    return [1+int(np.sum(np.delete(d[i],i)<=d[i,i])) for i in range(len(d))]
