"""Contiguous duration path log-mean probability per frame.
All frames in the chosen span are assigned to a nonempty ordered phone segment.
The null is the count C(T-1,U-1), not a learned background or calibrated posterior."""
import math,numpy as np,torch
def torch_score(lp,q,n,u):
    # lp [B,T,C], q [B,Umax] valid indices, n actual T, u query lengths.
    B,T,C=lp.shape;K=q.shape[1]
    if (n<u).any()or (u<1).any()or(n>T).any()or(u>K).any():raise ValueError('geometry')
    a=lp.gather(2,q[:,None,:].expand(B,T,K))
    c=torch.cat([torch.zeros_like(a[:,:1]),a.cumsum(1)],1)
    # Finite sentinel avoids all-negative-infinity backward; logits bounded in practice.
    v=c[:,:,0].clone();v[:,0]=-1e4
    i=torch.arange(B,device=lp.device);w=v[i,n];t=torch.arange(T+1,device=lp.device)
    for j in range(1,K):
        z=c[:,:,j];v=z+torch.cat([torch.full_like(v[:,:1],-1e4),torch.logcumsumexp(v[:,:-1]-z[:,:-1],dim=1)],1)
        v=torch.where(t[None,:]>=j+1,v,torch.full_like(v,-1e4))
        w=torch.where(u==j+1,v[i,n],w)
    nf=n.to(lp.dtype);uf=u.to(lp.dtype);null=torch.lgamma(nf)-torch.lgamma(uf)-torch.lgamma(nf-uf+1.)
    return (w-null)/nf
def numpy_score(lp,q):
    n=len(lp);u=len(q)
    if n<u or u<1:return None
    x=lp[:,q];c=np.r_[np.zeros((1,u)),np.cumsum(x,axis=0)]
    v=c[:,0].copy();v[0]=-np.inf
    for j in range(1,u):
        z=c[:,j];v=z+np.r_[-np.inf,np.logaddexp.accumulate(v[:-1]-z[:-1])]
        v[:j+1]=-np.inf
    return float((v[-1]-math.log(math.comb(n-1,u-1)))/n)
def stream_scores(lp,q,ends,durations=(4,6,8,10)):
    # A fixed query-length-scaled duration grid. End belongs to exact observed frame.
    u=len(q);res=np.full((len(ends),len(durations)),-1e6,float)
    for k,m in enumerate(durations):
        n=m*u;ix=np.flatnonzero(ends>=n)
        if not len(ix):continue
        idx=ends[ix,None]-n+np.arange(n)[None,:];x=lp[idx][:,:,q];c=np.concatenate([np.zeros((len(ix),1,u)),np.cumsum(x,axis=1)],1)
        v=c[:,:,0].copy();v[:,0]=-np.inf
        for j in range(1,u):
            z=c[:,:,j];v=z+np.c_[np.full(len(ix),-np.inf),np.logaddexp.accumulate(v[:,:-1]-z[:,:-1],axis=1)];v[:,:j+1]=-np.inf
        res[ix,k]=(v[:,-1]-math.log(math.comb(n-1,u-1)))/n
    return res.max(1)
