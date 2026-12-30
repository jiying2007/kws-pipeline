"""Tiny causal per-band attenuation: matched single-channel and spatial models."""
import torch
from torch import nn
class MaskNet(nn.Module):
 def __init__(self,bands=32,hidden=32):
  super().__init__()
  self.bands=bands;self.gru=nn.GRU(bands*4,hidden,batch_first=True)
  self.out=nn.Linear(hidden,bands)
  nn.init.zeros_(self.out.weight);nn.init.constant_(self.out.bias,1.4)
 def forward(self,features,hidden=None):
  state,hidden=self.gru(features,hidden);return torch.sigmoid(self.out(state)),hidden
def model_input(features,mu,sd,arm):
 x=(features-mu)/sd
 if arm=='mono':
  x=x.clone();x[...,mu.shape[-1]//4:]=0
 elif arm!='dual':raise ValueError(arm)
 return x
