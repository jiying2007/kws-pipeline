"""Ordinary paired-control scoring. No decoded target label is inferred from intent."""
import numpy as np

def validate_posterior(logp,classes,atol=1e-4):
    p=np.asarray(logp)
    if p.ndim!=2 or p.shape[0]==0 or p.shape[1]!=classes or not np.isfinite(p).all():
        raise ValueError("invalid posterior shape or values")
    if np.max(np.abs(np.logaddexp.reduce(p.astype(np.float64),axis=1)))>atol:
        raise ValueError("posterior must be normalized log probabilities")
    return np.ascontiguousarray(p,dtype=np.float32)

def permute_blank(logits,blank):
    """Reorder blank to zero, retaining all nonblank classes in original order."""
    x=np.asarray(logits,dtype=np.float32)
    if x.ndim!=2 or not 0<=blank<x.shape[1] or not np.isfinite(x).all():
        raise ValueError("invalid logits or blank")
    order=[blank]+[i for i in range(x.shape[1]) if i!=blank]
    a=x[:,order];a=a-np.logaddexp.reduce(a,axis=1,keepdims=True)
    return validate_posterior(a,x.shape[1]),{old:new for new,old in enumerate(order)}

def greedy_contains(logp,query):
    q=tuple(query)
    if not q or 0 in q:raise ValueError("query must have nonblank symbols")
    a=np.argmax(logp,axis=1)
    ids=tuple(int(x)for i,x in enumerate(a)if x and(i==0 or x!=a[i-1]))
    return any(ids[i:i+len(q)]==q for i in range(len(ids)-len(q)+1))

def paired_gate(scores,threshold):
    x=np.asarray(scores,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]%2 or not np.isfinite(x).all() or np.any((x<0)|(x>1+1e-6)):
        raise ValueError("invalid paired scores")
    if not np.isfinite(threshold) or threshold<0:raise ValueError("invalid threshold")
    rival=x.reshape(len(x),-1,2)[:,:,::-1].reshape(x.shape)
    return (x>=threshold)&(x>rival)

def calibrate(scores,positive_columns):
    """Use only declared ordinary dev rows; include query-absent controls (-1)."""
    x=np.asarray(scores,dtype=np.float64);p=np.asarray(positive_columns,dtype=np.int64)
    if x.ndim!=2 or len(x)!=len(p) or len(x)==0 or np.any((p<-1)|(p>=x.shape[1])):
        raise ValueError("invalid labels")
    winners=paired_gate(x,0)
    negative=(np.arange(x.shape[1])[None,:]!=p[:,None])
    return float(np.nextafter(np.max(np.where(negative&winners,x,0.0)),np.inf))
