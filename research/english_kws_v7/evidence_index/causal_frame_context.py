"""Small causal context heads over already extracted frame features.
This does not make a noncausal feature encoder causal.
"""
import torch
from torch import nn
from torch.nn import functional as F

def causal_mean(x, width=3):
    if x.ndim!=3 or x.shape[1]<1 or not isinstance(width,int) or isinstance(width,bool) or width<1:
        raise ValueError("B,T,D nonempty frames and positive width required")
    z=F.pad(x.transpose(1,2),(width-1,0),mode='replicate')
    return F.avg_pool1d(z,width,stride=1).transpose(1,2)

class MeanReadout(nn.Module):
    def __init__(self,dim,classes,width=3):
        super().__init__();self.linear=nn.Linear(dim,classes);self.width=width
    def forward(self,x):return self.linear(causal_mean(x,self.width))

class ResidualDepthwiseReadout(nn.Module):
    def __init__(self,dim,classes,width=3):
        super().__init__()
        if not isinstance(width,int) or isinstance(width,bool) or width<1:raise ValueError("positive width required")
        self.linear=nn.Linear(dim,classes);self.width=width
        self.conv=nn.Conv1d(dim,dim,width,groups=dim,bias=False)
        nn.init.zeros_(self.conv.weight)
    def forward(self,x):
        if x.ndim!=3 or x.shape[1]<1:raise ValueError("B,T,D nonempty frames required")
        z=F.pad(x.transpose(1,2),(self.width-1,0),mode='replicate')
        return self.linear(x+self.conv(z).transpose(1,2))
