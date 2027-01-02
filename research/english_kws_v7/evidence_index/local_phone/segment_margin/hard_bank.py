"""Exact same-length full-query min-max screen for TRAIN absent words only."""
import numpy as np
from bottleneck import MIN_D,MAX_D
def scores(e,queries):
    # Batch same length queries; return score by endpoint; no approximate pruning.
    e=np.asarray(e,dtype=np.float64);q=np.asarray(queries,dtype=np.int64);Q,U=q.shape;T=len(e)
    a=np.take(e,q,axis=1).transpose(1,2,0);c=np.concatenate([np.zeros((Q,U,1)),np.cumsum(a,axis=2)],axis=2)
    d=np.arange(MIN_D,MAX_D+1);t=np.arange(T+1);st=t[:,None]-d;ok=st>=0;st=st.clip(0)
    prev=np.full((Q,T+1),1e4)
    for j in range(U):
        seg=(c[:,j,:,None]-c[:,j,st])/d
        prev=np.where(ok[None],np.minimum(prev[:,st],seg),-1e4).max(-1)
    return prev[:,1:]
def mine(e,bank,mask,k=2):
    if len(bank)<k or len(set(bank))!=len(bank)or not mask.any():raise ValueError('mining geometry')
    out=[];cells=0
    for a in range(0,len(bank),32):
        words=bank[a:a+32];v=scores(e,words);cells+=v.size;best=np.max(v[:,mask],axis=1);out.extend((float(z),w)for z,w in zip(best,words))
    out.sort(key=lambda w:(-w[0],w[1]));return [w for s,w in out[:k]],cells,[s for s,w in out[:k]]
