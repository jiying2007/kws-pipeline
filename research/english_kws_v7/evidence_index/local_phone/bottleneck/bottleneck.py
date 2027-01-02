"""Exact causal contiguous max-min per-phone evidence, variable segment duration.

D_j(t)=max_d min(D_{j-1}(t-d), mean(e_j[t-d:t])).
D_0(t)=+inf permits a start anywhere; min duration prevents one-frame spike.
Score is discriminatively trained log-odds evidence, not a calibrated probability.
"""
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
MIN_D=2;MAX_D=18
def torch_path(e,q,u):
    # e B,T,39; q B,U (padded 0); u B
    B,T,C=e.shape;U=q.shape[1];a=e.gather(2,q[:,None,:].expand(B,T,U)).transpose(1,2)
    c=torch.cat([torch.zeros_like(a[:,:,:1]),a.cumsum(-1)],-1)
    t=torch.arange(T+1,device=e.device);ds=torch.arange(MIN_D,MAX_D+1,device=e.device);st=t[:,None]-ds[None,:];valid=st>=0;st=st.clamp_min(0)
    seg=(c[:,:,:,None]-c[:,:,st])/ds
    seg=seg.masked_fill(~valid[None,None,:,:],-1e4)
    prev=torch.full((B,T+1),1e4,device=e.device,dtype=e.dtype);out=torch.full_like(prev,-1e4)
    for j in range(U):
        p=torch.minimum(prev[:,st],seg[:,j]).amax(-1)
        out=torch.where((u==j+1)[:,None],p,out);prev=p
    return out[:,1:]
def numpy_path(e,q):
    e=np.asarray(e,dtype=np.float64);T=len(e);u=len(q);a=e[:,list(q)].T;c=np.concatenate([np.zeros((u,1)),np.cumsum(a,axis=1)],axis=1)
    d=np.arange(MIN_D,MAX_D+1);t=np.arange(T+1);st=t[:,None]-d;ok=st>=0;st=st.clip(0);seg=(c[:,:,None]-c[:,st])/d;seg=np.where(ok[None],seg,-1e4);prev=np.full(T+1,1e4)
    for j in range(u):prev=np.max(np.minimum(prev[st],seg[j]),axis=1)
    return prev[1:]
class Evidence(nn.Module):
    def __init__(self,trunk):
        super().__init__();self.trunk=trunk
        self.residual=nn.Linear(64,39);nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
    def forward(self,x):
        z,h=self.trunk(x,return_hidden=True);lp=F.log_softmax(z,dim=-1)
        p=lp[:,:,:39];odds=p-torch.log1p(-p.exp().clamp(max=1-1e-6))
        # Bounded residual has its own supervised discriminative training objective.
        return lp,odds+2*torch.tanh(self.residual(h))
