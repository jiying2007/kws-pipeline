"""Complete, source-stratified pairs and standalone acoustic scores."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
def complete_pairs(rows,qualified,split):
 groups=defaultdict(dict)
 for i,r in enumerate(rows):
  if r['part']!=split:continue
  key=(r['family'],r['source'],r['carrier'])
  if r['role'] in groups[key]:raise ValueError('duplicate role')
  groups[key][r['role']]=i
 if any(set(v)!={0,1} for v in groups.values()):raise ValueError('missing role')
 return {k:(v[0],v[1]) for k,v in groups.items() if qualified[v[0]] and qualified[v[1]]}
class LocalVB(nn.Module):
 def __init__(self):
  super().__init__();self.features=nn.Sequential(nn.Conv1d(40,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1));self.head=nn.Linear(32,1)
 def forward(self,x):return self.head(self.features(x.transpose(1,2)).squeeze(-1)).squeeze(-1)
def paired_loss(scores,rank_weight=0.):
 if scores.ndim!=2 or scores.shape[1]!=2:raise ValueError('ordered V/B pairs required')
 abs_loss=F.softplus(scores[:,0]).mean()/2+F.softplus(-scores[:,1]).mean()/2
 return abs_loss+rank_weight*F.softplus(1.-(scores[:,1]-scores[:,0])).mean()
