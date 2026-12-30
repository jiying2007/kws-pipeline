"""Low-rank residual on frozen native CTC head, only nonblank logits trainable.
Identity-only and unrestricted use identical trainable parameters/schedule."""
import torch
from torch import nn
from torch.nn import functional as F
class NativeAdapter(nn.Module):
    def __init__(self,hidden=1024,classes=56,blank=53,rank=8):
        super().__init__()
        if not 0<=blank<classes or rank<1:raise ValueError('shape')
        self.hidden=hidden;self.classes=classes;self.blank=blank
        self.u=nn.Linear(hidden,rank,bias=False);self.v=nn.Linear(rank,classes-1,bias=False);nn.init.normal_(self.u.weight,std=.02);nn.init.zeros_(self.v.weight)
    def forward(self,h,base,identity):
        if h.shape[:-1]!=base.shape[:-1] or h.shape[-1]!=self.hidden or base.shape[-1]!=self.classes:raise ValueError('shape')
        z=F.layer_norm(h,(self.hidden,));d=2*torch.tanh(self.v(torch.tanh(self.u(z)))/2)
        nb=torch.cat([base[...,:self.blank],base[...,self.blank+1:]],-1);nb2=nb+d
        if identity:
            logtotal=torch.logsumexp(base,-1,keepdim=True);gate=torch.logsumexp(nb,-1,keepdim=True)-logtotal
            non=F.log_softmax(nb2,-1)+gate;bl=base[...,self.blank:self.blank+1]-logtotal
            return torch.cat([non[...,:self.blank],bl,non[...,self.blank:]],-1)
        return F.log_softmax(torch.cat([nb2[...,:self.blank],base[...,self.blank:self.blank+1],nb2[...,self.blank:]],-1),-1)
