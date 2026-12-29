"""Candidate-only CTC residual refiner with equal-size forward vs visible-bidirectional controls."""
import torch
from torch import nn

def reverse_valid(x,lengths):
    if x.ndim!=3 or lengths.shape!=(len(x),) or lengths.is_floating_point() or torch.any(lengths<1)or torch.any(lengths>x.shape[1]):
        raise ValueError('invalid visible lengths')
    t=torch.arange(x.shape[1],device=x.device)[None,:]
    idx=torch.where(t<lengths[:,None],lengths[:,None]-1-t,t)
    return x.gather(1,idx[:,:,None].expand_as(x))

class ConditionalEmissionRefiner(nn.Module):
    def __init__(self,dim=544,hidden=64,reverse=False):
        super().__init__();self.reverse=bool(reverse)
        self.project=nn.Linear(dim,hidden);self.a=nn.GRU(hidden,hidden,batch_first=True);self.b=nn.GRU(hidden,hidden,batch_first=True)
        self.out=nn.Linear(2*hidden,127)
        with torch.no_grad():self.out.weight.zero_();self.out.bias.zero_()
    def forward(self,x,base_logp,lengths):
        if x.ndim!=3 or base_logp.shape!=(*x.shape[:2],127) or lengths.shape!=(len(x),) or lengths.is_floating_point() or torch.any(lengths<1)or torch.any(lengths>x.shape[1]):
            raise ValueError('invalid model input')
        h=torch.relu(self.project(x));a,_=self.a(h)
        if self.reverse:
            z=reverse_valid(h,lengths);b,_=self.b(z);b=reverse_valid(b,lengths)
        else:b,_=self.b(h)
        return (base_logp+self.out(torch.cat((a,b),-1))).log_softmax(-1)
