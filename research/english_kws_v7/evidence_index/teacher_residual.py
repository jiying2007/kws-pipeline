"""Zero-init label-independent residual on frozen strong teacher output.
No alignment against noisy vs clean frame indices; only same-input clean anchor."""
import torch
from torch import nn
class Residual(nn.Module):
    def __init__(self,kind,mean,std,rank=32):
        super().__init__()
        dim=1024 if kind=='hidden'else 127
        if kind not in ('hidden','logit') or mean.shape!=(dim,)or std.shape!=(dim,)or not torch.isfinite(mean).all()or not torch.isfinite(std).all()or (std<=0).any():raise ValueError('normalization')
        self.kind=kind;self.register_buffer('mean',mean);self.register_buffer('std',std);self.register_buffer('indices',torch.arange(1024)%127)
        self.down=nn.Linear(1024,rank,bias=False);self.up=nn.Linear(rank,127,bias=False);nn.init.zeros_(self.up.weight)
    def forward(self,hidden,logp):
        if hidden.shape[:-1]!=logp.shape[:-1]or hidden.shape[-1]!=1024 or logp.shape[-1]!=127:raise ValueError('shape')
        x=hidden if self.kind=='hidden'else logp
        x=(x-self.mean)/self.std
        if self.kind=='logit':x=x[...,self.indices]/(1024/127)**.5
        return torch.log_softmax(logp+self.up(torch.tanh(self.down(x))),dim=-1)
