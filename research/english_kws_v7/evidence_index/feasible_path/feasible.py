"""Strict monotone feasible-path gate. No change to score floor or window.
If a strictly increasing sequence of eligible slots exists, earliest-first
greedy succeeds: each step leaves at least as many slots as every alternative.
"""
import numpy as np

def feasible(x, floor=0.):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or not a.shape[0] or not np.isfinite(a).all() or not np.isfinite(floor):
        raise ValueError("invalid evidence")
    start=0; path=[]
    for row in a:
        k=np.flatnonzero(row[start:]>floor)
        if not len(k): return None
        pos=start+int(k[0]);path.append(pos);start=pos+1
    return path

def batch_gates(x, ends, width=48, floor=0.):
    """Batch exact legacy max-sum then minimum vs existence of eligible path.
    x shape (phones,frames); ends exclusive. Tie break mirrors legacy DP."""
    x=np.asarray(x,float);ends=np.asarray(ends,dtype=int)
    if x.ndim!=2 or not x.shape[0] or not np.isfinite(x).all() or not np.isfinite(floor) or width<1 or np.any((ends<1)|(ends>x.shape[1])):
        raise ValueError("invalid scan")
    m,n=x.shape;k=len(ends);idx=ends[:,None]-width+np.arange(width)[None,:]
    a=x[:,np.clip(idx,0,n-1)];a=np.where(idx[None,:,:]>=0,a,-np.inf)
    d=a[0].copy();backs=[]
    for j in range(1,m):
        v=np.maximum.accumulate(d,axis=1)
        b=np.maximum.accumulate(np.where(d==v,np.arange(width),-1),axis=1)
        d=np.concatenate([np.full((k,1),-np.inf),v[:,:-1]],axis=1)+a[j]
        backs.append(np.concatenate([np.full((k,1),-1),b[:,:-1]],axis=1))
    t=d.argmax(1);ix=np.arange(k);ok=np.isfinite(d[ix,t]);weak=a[-1,ix,t]
    for j,b in reversed(list(enumerate(backs))):
        t=b[ix,t];weak=np.minimum(weak,a[j,ix,np.maximum(0,t)])
    old=ok&(weak>floor)&(d.max(1)/m>floor)
    t=np.full(k,-1)
    for row in a:
        t=np.where((np.arange(width)[None,:]>t[:,None])&(row>floor),np.arange(width),width).min(1)
    new=t<width
    if np.any(old&~new):raise RuntimeError("legacy cannot exceed feasible path")
    return old,new
