import numpy as np

def bin_indices(n,bins=4):
    if type(n)is not int or type(bins)is not int or n<bins or bins<1:raise ValueError('insufficient interval frames')
    return np.arange(n)*bins//n

def pool_bins(h,bins=4):
    x=np.asarray(h,float)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('bad hidden')
    k=bin_indices(len(x),bins)
    return np.stack([x[k==i].mean(0)for i in range(bins)]).reshape(-1),k

def pool_backward(g,k,d):
    g=np.asarray(g,float);k=np.asarray(k,int)
    if k.ndim!=1 or len(k)==0 or g.ndim!=1 or d<1 or len(g)%d or not np.isfinite(g).all()or not np.array_equal(k,bin_indices(len(k),len(g)//d)):raise ValueError('bad pool gradient')
    G=g.reshape(-1,d);return G[k]/np.bincount(k)[k,None]

def temporal_interval_distance(h,W,b,Q,min_ticks=5,max_ticks=35,bins=4):
    h,W,b,Q=map(lambda a:np.asarray(a,float),(h,W,b,Q))
    if h.ndim!=2 or W.ndim!=2 or W.shape[0]!=h.shape[1]*bins or b.shape!=(W.shape[1],)or Q.ndim!=2 or Q.shape[1]!=W.shape[1]or not all(np.isfinite(a).all()for a in (h,W,b,Q)) or not bins<=min_ticks<=max_ticks:raise ValueError('invalid temporal interval')
    T,D=h.shape;cs=np.r_[np.zeros((1,D)),np.cumsum(h,axis=0)];normQ=Q/np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-8);v=np.full((T,min(max_ticks,T),len(Q)),np.inf)
    for age in range(min_ticks-1,v.shape[1]):
        n=age+1;end=np.arange(age,T);s=end-age
        # Integer ceil boundaries are exact for floor(i*bins/n) assignment.
        edges=(np.arange(bins+1)*n+bins-1)//bins
        pool=np.concatenate([(cs[s+edges[j+1]]-cs[s+edges[j]])/(edges[j+1]-edges[j])for j in range(bins)],axis=1)
        e=pool@W+b;e/=np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-8)
        v[end,age]=1-np.clip(e@normQ.T,-1,1)
    return v
