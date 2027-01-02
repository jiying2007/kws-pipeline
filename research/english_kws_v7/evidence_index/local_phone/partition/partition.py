"""Exact conditional same-span segment partition; all labels, all nonempty durations."""
import math, torch, numpy as np
def torch_free(lp,n,u):
    B,T,C=lp.shape
    if (n<u).any() or (u<1).any() or (n>T).any(): raise ValueError('geometry')
    c=torch.cat([torch.zeros_like(lp[:,:1]),lp.cumsum(1)],1)
    t=torch.arange(T+1,device=lp.device)
    v=torch.logsumexp(c,-1)
    v=torch.where(t[None,:]>=1,v,torch.full_like(v,-1e4))
    i=torch.arange(B,device=lp.device); w=v[i,n]
    for j in range(1,int(u.max())):
        a=torch.logcumsumexp(v[:,:-1,None]-c[:,:-1],dim=1)
        v=torch.cat([torch.full_like(v[:,:1],-1e4),torch.logsumexp(c[:,1:]+a,-1)],1)
        v=torch.where(t[None,:]>=j+1,v,torch.full_like(v,-1e4))
        w=torch.where(u==j+1,v[i,n],w)
    nf=n.to(lp.dtype);uf=u.to(lp.dtype)
    return (w-torch.lgamma(nf)+torch.lgamma(uf)+torch.lgamma(nf-uf+1))/nf

def adjusted(raw,free,n,u):
    return raw+torch.minimum(raw-free,torch.zeros_like(raw))*n/u

def hard_window(z,ends,grid,valid,u,free_windows,conditional,cache):
    # Runtime raw-first duration choice, then conditional endpoint maximum.
    g=np.where(valid,grid,-1e6); j=g.argmax(1); upper=g[np.arange(len(ends)),j]
    order=np.argsort(-upper,kind='stable'); best=-1e6; winner=None; count=0
    for k in order:
        raw=upper[k]
        if raw<=-1e5 or raw<best:break
        n=(4,6,8,10)[j[k]]*u; e=int(ends[k])
        if conditional:
            key=(e,n,u)
            if key not in cache:
                cache[key]=free_windows(z,np.array([e]),n,u)[0];count+=1
            value=raw+min(0.,raw-cache[key])*n/u
        else:value=raw
        if value>best or (value==best and (winner is None or e<winner[0]+winner[1])):
            best=value;winner=(e-n,n)
    return winner,count
