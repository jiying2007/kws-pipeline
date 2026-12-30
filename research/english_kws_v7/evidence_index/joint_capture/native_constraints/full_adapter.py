import torch
from torch import nn
from torch.nn import functional as F
class FullAdapter(nn.Module):
    """Full nonblank residual; base blank probability preserved, zero init."""
    def __init__(self,hidden=1024,classes=56,blank=53):
        super().__init__();self.hidden=hidden;self.classes=classes;self.blank=blank
        self.w=nn.Linear(hidden,classes-1,bias=False);nn.init.zeros_(self.w.weight)
    def forward(self,h,base,identity=True):
        if not identity:raise ValueError('fixed identity-only')
        d=2*torch.tanh(self.w(F.layer_norm(h,(self.hidden,)))/2)
        nb=torch.cat((base[...,:self.blank],base[...,self.blank+1:]),-1)
        total=torch.logsumexp(base,-1,keepdim=True);gate=nb.logsumexp(-1,keepdim=True)-total
        non=F.log_softmax(nb+d,-1)+gate;bl=base[...,self.blank:self.blank+1]-total
        return torch.cat((non[...,:self.blank],bl,non[...,self.blank:]),-1)
