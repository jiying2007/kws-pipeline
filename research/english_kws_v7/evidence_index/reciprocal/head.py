"""Shared open-vocabulary ordered query head on frozen native student features.
No train-only teacher projector. Exact normalized placement score over valid slots."""
import torch
from torch import nn
from torch.nn import functional as F
WINDOW=64;MAXQ=16;PAD=39

def partition(e,valid,lengths):
    B,M,T=e.shape;neg=torch.full_like(e[:,0,:],-1e4)
    d=torch.where(valid,e[:,0,:],neg)
    for j in range(1,M):
        v=torch.cat([neg[:,:1],torch.logcumsumexp(d,dim=1)[:,:-1]],1)
        nxt=torch.where(valid,e[:,j,:]+v,neg)
        d=torch.where((lengths>j)[:,None],nxt,d)
    return torch.logsumexp(d,1)
class Head(nn.Module):
    def __init__(self,n=64,d=32):
        super().__init__();self.phone=nn.Embedding(40,d,padding_idx=PAD);self.text=nn.Conv1d(d,d,3,padding=1);self.acoustic=nn.Linear(n,d);self.qproj=nn.Linear(d,d);self.bias=nn.Linear(d,1);self.scale=nn.Parameter(torch.tensor(2.));self.out=nn.Sequential(nn.Linear(4,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x,valid,q,lengths):
        if x.ndim!=3 or x.shape[1]!=WINDOW or q.shape[1]!=MAXQ:raise ValueError('shape')
        if (lengths<1).any()or (lengths>MAXQ).any()or (valid.sum(1)<lengths).any():raise ValueError('path geometry')
        live=torch.arange(MAXQ,device=q.device)[None,:]<lengths[:,None]
        p=self.phone(q);v=self.qproj(p+F.relu(self.text(p.transpose(1,2)).transpose(1,2)))
        a=F.normalize(self.acoustic(x),dim=-1);b=F.normalize(v,dim=-1)
        e=torch.bmm(b,a.transpose(1,2))*F.softplus(self.scale)+self.bias(v)
        nq=int(lengths.max());ep=e[:,:nq];z=(partition(ep,valid,lengths)-partition(torch.zeros_like(ep),valid,lengths))/lengths
        maxs=e.masked_fill(~valid[:,None,:],-1e4).max(-1).values
        av=(maxs*live).sum(1)/lengths;mn=maxs.masked_fill(~live,1e4).min(1).values
        # Explicit length is included in the matched geometry-only control.
        return self.out(torch.stack([z,av,mn,lengths.float()/MAXQ],1))[:,0]

def windows(seq,ends):
    """Exact actual causal slots; left padding excluded from path algebra."""
    import numpy as np
    ends=np.asarray(ends,dtype=np.int64);idx=ends[:,None]-WINDOW+np.arange(WINDOW)[None,:]
    if np.any(ends>len(seq))or np.any(ends<=0):raise ValueError('ends')
    valid=idx>=0
    return seq[np.maximum(idx,0)]*valid[:,:,None],valid
