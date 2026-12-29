"""Identity-initialized low-rank causal residual for 256 pretrained channels.
The remaining 160 raw acoustic channels are untouched. The upstream frozen
encoder is not claimed causal within the visible segment.
"""
import torch
from torch import nn
import torch.nn.functional as F
class CausalFeatureAdapter(nn.Module):
 def __init__(self,dim=416,stage=256,width=32):
  super().__init__()
  if not 0<stage<dim or width<=0:raise ValueError('geometry')
  self.stage=stage
  self.down=nn.Linear(dim,width);self.temporal=nn.Conv1d(width,width,3,groups=width);self.up=nn.Linear(width,stage)
  nn.init.zeros_(self.up.weight);nn.init.zeros_(self.up.bias)
 def forward(self,x):
  if x.ndim!=3 or x.shape[-1]!=self.down.in_features:raise ValueError('geometry')
  h=torch.relu(self.down(x)).transpose(1,2)
  h=torch.relu(self.temporal(F.pad(h,(2,0))).transpose(1,2))
  return torch.cat((x[:,:,:self.stage]+self.up(h),x[:,:,self.stage:]),-1)
def masked_mse(a,b,mask):
 if a.shape!=b.shape or a.shape[:2]!=mask.shape or mask.dtype!=torch.bool:raise ValueError('geometry')
 if not mask.any():return a.sum()*0.
 return (a[mask]-b[mask]).square().mean()
