"""Compact causal dual-track feature model; no query/oracle geometry input."""
import torch
from torch import nn
from torch.nn import functional as F
class Block(nn.Module):
 def __init__(self,c,d):
  super().__init__();self.d=d;self.dw=nn.Conv1d(c,c,5,dilation=d,groups=c);self.mix=nn.Conv1d(c,c,1);self.norm=nn.LayerNorm(c)
 def forward(self,x):
  y=self.dw(F.pad(x,(4*self.d,0)));y=self.mix(F.relu(y));return self.norm((x+y).transpose(1,2)).transpose(1,2)
class SVDFTrack(nn.Module):
 def __init__(self,c=64,h=48):
  super().__init__();self.inp=nn.Linear(128,c);self.shared=nn.Sequential(*(Block(c,d)for d in (1,2,4,8)))
  self.track=nn.ModuleList([nn.Sequential(nn.Conv1d(c,h,1),Block(h,1))for _ in range(2)])
  self.phone=nn.ModuleList([nn.Linear(h+32,40)for _ in range(2)]);self.activity=nn.ModuleList([nn.Linear(h+32,1)for _ in range(2)])
 def forward(self,x):
  a=self.shared(self.inp(x).transpose(1,2));p=[];v=[]
  for j,g in enumerate(self.track):
   z=torch.cat([g(a).transpose(1,2),x[:,:,:32]],-1);p.append(self.phone[j](z).log_softmax(-1));v.append(self.activity[j](z).squeeze(-1))
  return torch.stack(p,1),torch.stack(v,1),None
def assignment_loss(cost):
 if cost.ndim!=3 or cost.shape[1:]!=(2,2):raise ValueError("two-track cost")
 direct=cost[:,0,0]+cost[:,1,1];swap=cost[:,0,1]+cost[:,1,0]
 return torch.minimum(direct,swap).mean()/2,swap<direct
