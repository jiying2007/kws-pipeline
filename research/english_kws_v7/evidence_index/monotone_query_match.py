"""Research-only query-conditioned discriminative acoustic matcher.
Bounded monotone token emissions, no query ID or known carrier boundary.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

def monotone_features(sim,lengths,q_lengths,max_gap=16,gap_penalty=.03):
    # sim [B,T,L], one token per distinct time, local start/end anywhere.
    B,T,L=sim.shape;device=sim.device
    tm=torch.arange(T,device=device)[None,:]<lengths[:,None]
    qm=torch.arange(L,device=device)[None,:]<q_lengths[:,None]
    z=sim.masked_fill(~tm[:,:,None],-1000.)
    ix=torch.arange(T,device=device,dtype=sim.dtype)
    dp=z[:,:,0];ends=[dp.max(1).values]
    for k in range(1,L):
        a=dp+gap_penalty*ix
        pool=F.max_pool1d(F.pad(a[:,:-1,None].transpose(1,2),(max_gap,0),value=-1000.),max_gap,stride=1)[:,0]
        dp=(pool-gap_penalty*(ix-1)+z[:,:,k]).masked_fill(~tm,-1000.)
        ends.append(dp.max(1).values)
    ordered=torch.stack(ends,1).gather(1,(q_lengths-1)[:,None])[:,0]/q_lengths
    token=z.max(1).values
    mean=(token*qm).sum(1)/q_lengths
    worst=token.masked_fill(~qm,1000.).min(1).values
    return torch.stack([ordered,mean,worst,ordered-mean],1)

class QueryMatcher(nn.Module):
    def __init__(self,dim=48,max_gap=16):
        super().__init__();self.audio=nn.Sequential(nn.Linear(672,64),nn.GELU(),nn.Linear(64,dim));self.text=nn.Embedding(127,dim,padding_idx=0);self.score=nn.Linear(4,1);self.max_gap=max_gap
        with torch.no_grad():self.score.weight.copy_(torch.tensor([[.8,.1,.25,.1]]));self.score.bias.fill_(-1.)
    def encode(self,x):
        return F.normalize(self.audio(x),dim=-1,eps=1e-6)
    def query(self,h,lengths,q,ql):
        e=F.normalize(self.text(q),dim=-1,eps=1e-6);sim=8.*torch.bmm(h,e.transpose(1,2))
        return self.score(monotone_features(sim,lengths,ql,self.max_gap)).squeeze(-1)
    def forward(self,x,lens,full,fl,pre,pl,body,bl):
        h=self.encode(x);return torch.stack([self.query(h,lens,full,fl),self.query(h,lens,pre,pl),self.query(h,lens,body,bl)],1)
