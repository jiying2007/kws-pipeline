"""Small zero-residual adapter and V1282 factorized head for actual matched noise study."""
import torch
from torch import nn
from factorized import FactorizedHead
class NoiseAdapter(nn.Module):
 def __init__(self,dim=96,hidden=48):
  super().__init__();self.residual=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,dim));nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias);self.head=FactorizedHead(dim)
 def representation(self,x):return x+self.residual(x)
 def forward(self,x):
  z=self.representation(x);p,q,e=self.head(z);return p,q,e,z
