"""Fixed released spans, shared query-specific local evidence and separate rejection."""
import numpy as np,torch
from torch import nn
MAX=8
def cube(lp,s,d,qs):
    q=np.array(qs,int);k=q.shape[1];s=np.asarray(s,int);d=np.asarray(d,int);assert k<=MAX and np.all(d>=k)
    p=np.r_[np.zeros((1,40)),np.cumsum(lp,0,dtype=np.float64)]
    # all features from frames prior to release end
    b=s[:,None]+d[:,None]*np.arange(k+1)[None,:]//k
    l,r=b[:,:-1],b[:,1:];n=r-l
    t=(p[r]-p[l])/n[:,:,None]
    mid=l+n//2;cl=l+n//4;cr=r-n//4
    c=(p[cr]-p[cl])/np.maximum(1,cr-cl)[:,:,None]
    a=(p[mid]-p[l])/np.maximum(1,mid-l)[:,:,None];z=(p[r]-p[mid])/np.maximum(1,r-mid)[:,:,None]
    def gather(x):return x[:,np.arange(k)[None,:],q]
    x=gather(t);# maximum non-query phone for each slot
    best=np.argsort(t[:,:,:39],axis=-1)[:,:,-2:];top=best[:,:,-1];second=best[:,:,-2]
    alt=np.where(top[:,None,:]==q[None,:,:],np.take_along_axis(t,second[:,:,None],-1)[:,:,0][:,None,:],np.take_along_axis(t,top[:,:,None],-1)[:,:,0][:,None,:])
    blank=np.broadcast_to(t[:,:,39][:,None,:],x.shape)
    f=np.stack((x,x-alt,x-blank,gather(c),gather(a),gather(z),blank),axis=-1).astype(np.float32)
    f2=np.zeros((len(s),len(q),MAX,7),np.float32);f2[:,:,:k]=f
    return f2,np.broadcast_to(np.arange(MAX)<k,f2.shape[:-1]).copy()
class Identity(nn.Module):
    def __init__(self):
        super().__init__();self.m=nn.Sequential(nn.Linear(7,16),nn.ReLU(),nn.Linear(16,1));nn.init.zeros_(self.m[-1].weight);nn.init.zeros_(self.m[-1].bias)
    def forward(self,f,valid,mu,sd):
        raw=f[...,0];r=self.m((f-mu)/sd).squeeze(-1);z=raw+r
        return (z*valid).sum(-1)/valid.sum(-1),z
def rejection_features(f,mask,z):
    def mean(x):return (x*mask).sum(-1)/mask.sum(-1)
    def low(x):return x.masked_fill(~mask,float('inf')).amin(-1)
    return torch.stack([mean(z),low(z),mean(f[...,0]),low(f[...,0]),mean(f[...,1]),low(f[...,1]),mean(f[...,2]),mean(f[...,6])],-1)
class Reject(nn.Module):
    def __init__(self):super().__init__();self.m=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.m(x).squeeze(-1)
