"""Causal 20 ms acoustic backbone, optional zero-initialized residual."""
import torch
from torch import nn
import torch.nn.functional as F
class Net(nn.Module):
 def __init__(self,arm):
  super().__init__();self.conv=nn.Conv1d(160,96,3);self.gru=nn.GRU(96,96,batch_first=True);self.out=nn.Linear(96,43);self.arm=arm
  if arm!='base' and arm!='continue':
   self.res=nn.Linear(288,96,bias=False);nn.init.zeros_(self.res.weight)
 def forward(self,x,z=None,enable=True):
  a=torch.relu(self.conv(F.pad(x.transpose(1,2),(2,0))).transpose(1,2))
  if enable and hasattr(self,'res'):a=a+self.res(z)
  h,_=self.gru(a);return self.out(h).log_softmax(-1)

def aligned_pcm_clock(frame):
    if frame < 0:
        raise ValueError("negative frame")
    return 560+320*frame

def local_support():
    return 4192

def history_support():
    return 12512
