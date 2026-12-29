"""Causal cached 80ms features on a finer clock; never use future embeddings."""
import numpy as np
def repeat_latest(embedding,source_hop,target_hop,n_samples,initial):
    a=np.asarray(embedding);z=np.asarray(initial)
    if a.ndim!=2 or z.shape!=(a.shape[1],) or type(source_hop)is not int or type(target_hop)is not int or min(source_hop,target_hop)<=0 or source_hop%target_hop or len(a)!=n_samples//source_hop:raise ValueError('invalid grid')
    t=np.arange(target_hop,n_samples+1,target_hop,dtype=np.int64);i=t//source_hop-1
    out=np.vstack([z[None],a])[i+1]
    return t,out
