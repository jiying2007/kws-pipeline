"""Small matched-capacity contrast-conditioned local acoustic network."""
import torch
from torch import nn
class LocalContrast(nn.Module):
 def __init__(self,features=40):
  super().__init__();self.layers=nn.Sequential(nn.Conv1d(features,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1));self.head=nn.Linear(32,3)
 def forward(self,x):
  return self.head(self.layers(x.transpose(1,2)).squeeze(-1))
