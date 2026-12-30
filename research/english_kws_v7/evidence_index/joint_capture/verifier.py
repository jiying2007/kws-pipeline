"""Open-set verification of whole-query CTC alignments. Query is known; no unseen audio frames."""
import torch
from torch import nn
from torch.nn import functional as F
class Verifier(nn.Module):
 def __init__(self,kind='ordered'):
  super().__init__();self.kind=kind
  if kind=='score':self.head=nn.Sequential(nn.Linear(8,64),nn.SiLU(),nn.Linear(64,1));return
  self.audio=nn.Linear(102,32);self.text=nn.Embedding(40,32,padding_idx=0)
  if kind=='global':self.head=nn.Sequential(nn.Linear(32*4+8,64),nn.SiLU(),nn.Linear(64,1));return
  if kind not in ('ordered','ordered_aux'):raise ValueError('kind')
  self.local=nn.Sequential(nn.Linear(32*4,48),nn.SiLU(),nn.Linear(48,1))
  self.seq=nn.GRU(32*4+1,48,batch_first=True)
  self.head=nn.Sequential(nn.Linear(48+8+2,64),nn.SiLU(),nn.Linear(64,1))
 def pair(self,x,tok):
  a=self.audio(x);b=self.text(tok);return torch.cat([a,b,a*b,torch.abs(a-b)],-1)
 def local_score(self,x,tok):
  return self.local(self.pair(x,tok)).squeeze(-1)
 def forward(self,x,tok,g):
  if self.kind=='score':return self.head(g).squeeze(-1)
  mask=tok>0;length=mask.sum(-1).clamp_min(1)
  if self.kind=='global':
   a=(self.audio(x)*mask[...,None]).sum(1)/length[:,None];b=(self.text(tok)*mask[...,None]).sum(1)/length[:,None]
   return self.head(torch.cat([a,b,a*b,abs(a-b),g],-1)).squeeze(-1)
  p=self.pair(x,tok);s=self.local(p).squeeze(-1);z,_=self.seq(torch.cat([p,s[...,None]],-1));last=z[torch.arange(len(x),device=x.device),length-1]
  mean=(s*mask).sum(1)/length;mn=s.masked_fill(~mask,1e4).min(1).values
  return self.head(torch.cat([last,g,mean[:,None],mn[:,None]],-1)).squeeze(-1)
def bag_logits(score,valid):
 if score.shape!=valid.shape:raise ValueError('shape')
 v=score.masked_fill(~valid,-torch.inf).max(-1).values
 return torch.where(valid.any(-1),v,torch.full_like(v,-30.))
