"""Exact posterior occupancy on contiguous segments and competing deletion path.
A diagnostic of model path evidence, not actual phonetic duration truth."""
import math,numpy as np
def forward_backward(lp,q):
    n=len(lp);u=len(q)
    if not 1<=u<=n:raise ValueError('geometry')
    x=np.asarray(lp,dtype=np.float64)[:,q];al=np.full((n,u),-np.inf);be=np.full((n,u),-np.inf);al[0,0]=x[0,0]
    for t in range(1,n):
        al[t]=x[t]+np.logaddexp(al[t-1],np.r_[-np.inf,al[t-1,:-1]])
    z=al[-1,-1];be[-1,-1]=0.
    for t in range(n-2,-1,-1):
        b=be[t+1]+x[t+1];be[t]=np.logaddexp(b,np.r_[b[1:],-np.inf])
    p=np.exp(al+be-z)
    if not np.allclose(p.sum(1),1.,atol=1e-9,rtol=1e-9):raise ValueError('partition')
    return float((z-math.log(math.comb(n-1,u-1)))/n),p
def diagnostics(lp,q):
    z,p=forward_backward(lp,q);dur=p.sum(0);local=(p*np.asarray(lp)[:,q]).sum(0)/dur
    deletions=[forward_backward(lp,q[:i]+q[i+1:])[0]for i in range(len(q))]if len(q)>1 else []
    return dict(score=z,expected_frames=dur.tolist(),min_fraction=float(dur.min()/len(lp)),max_fraction=float(dur.max()/len(lp)),weakest_logp=float(local.min()),strongest_logp=float(local.max()),deletion_margin=float(z-max(deletions))if deletions else None,constant_margin=float(z-np.asarray(lp).mean(0).max()),mass_error=float(abs(p.sum(1)-1).max()))
def stream_grid(lp,q,ends,durations=(4,6,8,10)):
    u=len(q);out=np.full((len(ends),len(durations)),-1e6,float)
    for k,m in enumerate(durations):
        n=m*u;ix=np.flatnonzero(ends>=n)
        if not len(ix):continue
        idx=ends[ix,None]-n+np.arange(n)[None,:];x=lp[idx][:,:,q];c=np.concatenate([np.zeros((len(ix),1,u)),np.cumsum(x,axis=1)],1);v=c[:,:,0].copy();v[:,0]=-np.inf
        for j in range(1,u):
            z=c[:,:,j];v=z+np.c_[np.full(len(ix),-np.inf),np.logaddexp.accumulate(v[:,:-1]-z[:,:-1],axis=1)];v[:,:j+1]=-np.inf
        out[ix,k]=(v[:,-1]-math.log(math.comb(n-1,u-1)))/n
    return out
def exact_windows(lp,q,ends,n):
    """Identical physical spans for shorter competitor, independent of its own length grid."""
    if n<len(q)or (ends<n).any():raise ValueError('geometry')
    if not len(ends):return np.empty(0)
    idx=ends[:,None]-n+np.arange(n)[None,:];x=np.asarray(lp,dtype=np.float64)[idx][:,:,q];c=np.concatenate([np.zeros((len(ends),1,len(q))),np.cumsum(x,axis=1)],1);v=c[:,:,0].copy();v[:,0]=-np.inf
    for j in range(1,len(q)):
        z=c[:,:,j];v=z+np.c_[np.full(len(ends),-np.inf),np.logaddexp.accumulate(v[:,:-1]-z[:,:-1],axis=1)];v[:,:j+1]=-np.inf
    return (v[:,-1]-math.log(math.comb(n-1,len(q)-1)))/n
def raw_competing(lp,q,ends):
    """Raw winner duration stays fixed. Soft deletion penalty for three-phone
    query only, not a hard duration floor or new search over competitor lengths."""
    grid=stream_grid(lp,q,ends);j=grid.argmax(1);raw=grid.max(1);comp=raw.copy()
    if len(q)==3:
        for k,m in enumerate((4,6,8,10)):
            n=m*3;v=(j==k)&(raw>-1e5);e=ends[v]
            if not len(e):continue
            d=np.max([exact_windows(lp,q[:i]+q[i+1:],e,n)for i in range(3)],axis=0)
            comp[v]=raw[v]+np.minimum(0.,raw[v]-d)
    return raw,comp
def fixed_competing(lp,q):
    z=forward_backward(lp,q)[0]
    if len(q)!=3:return z
    d=max(forward_backward(lp,q[:i]+q[i+1:])[0]for i in range(3));return z+min(0.,z-d)
