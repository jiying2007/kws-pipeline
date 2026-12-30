"""Phone-loop HMM constrained keyword and open background on identical physical spans.
State 0 is explicit non-speech, never CTC blank. Independent renewal transition events.
"""
import torch
from torch import nn
from torch.nn import functional as F
class OccupancyHead(nn.Module):
 def __init__(self,dim=96,hidden=64):
  super().__init__();self.phone=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,39));self.speech=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,1))
 def forward(self,x):
  q=self.phone(x);s=self.speech(x).squeeze(-1)
  return torch.cat([F.logsigmoid(-s)[...,None],F.logsigmoid(s)[...,None]+F.log_softmax(q,-1)],-1),q,s

def span_evidence(lp,queries,q_lengths,lengths,prior,selfp,conditional=False):
 """Exact log evidence (finite sentinel -1e4 for unreachable paths for stable grads).
 lp BxTx40, queries BxL padded zero, durations T>=L. Optional explicit leading/trailing sil.
 Same stochastic phone-loop prior and self-transition in both graphs.
 """
 B,T,C=lp.shape
 if C!=len(prior) or queries.shape[0]!=B:raise ValueError('shape')
 lp=lp.double();prior=prior.double();selfp=selfp.double()
 pl=prior.log();sl=selfp.log();ll=torch.log1p(-selfp)
 # States 0 lead SIL,1..L phones,L+1 trailing SIL. Invalid tail beyond query lengths remains unreachable.
 q=torch.cat([torch.zeros_like(queries[:,:1]),queries,torch.zeros_like(queries[:,:1])],1)
 valid=torch.arange(q.shape[1],device=q.device)[None,:]<=q_lengths[:,None]+1
 a=torch.full(q.shape,-1e4,device=lp.device,dtype=lp.dtype)
 a[:,0]=pl[0]+lp[:,0,0];a[:,1]=(torch.log1p(-prior[0]) if conditional else pl[q[:,1]])+lp[torch.arange(B),0,q[:,1]]
 b=pl+lp[:,0];ss=sl[q];tr=ll[q[:,:-1]]+(0. if conditional else pl[q[:,1:]])
 for t in range(1,T):
  emit=lp[:,t].gather(1,q);adv=torch.cat([torch.full_like(a[:,:1],-1e4),a[:,:-1]+tr],1)
  aa=(torch.logaddexp(a+ss,adv)+emit).masked_fill(~valid,-1e4)
  jump=torch.logsumexp(b+ll,dim=1,keepdim=True)+pl
  bb=torch.logaddexp(b+sl,jump)+lp[:,t]
  use=t<lengths[:,None];a=torch.where(use,aa,a);b=torch.where(use,bb,b)
 idx=torch.arange(B,device=q.device);num=torch.logaddexp(a[idx,q_lengths],a[idx,q_lengths+1]);den=torch.logsumexp(b,dim=1)
 return num,den
