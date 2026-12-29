"""Trainable query completion matcher with a distinct recent-completion head."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from monotone_query_match import QueryMatcher

def recent_features(sim,lengths,q_lengths,last_frames=24,max_gap=16,gap_penalty=.03):
    B,T,L=sim.shape;device=sim.device;tm=torch.arange(T,device=device)[None,:]<lengths[:,None];recent=tm&(torch.arange(T,device=device)[None,:]>=(lengths-last_frames).clamp(min=0)[:,None])
    qm=torch.arange(L,device=device)[None,:]<q_lengths[:,None];z=sim.masked_fill(~tm[:,:,None],-1000.);ix=torch.arange(T,device=device,dtype=sim.dtype);dp=z[:,:,0]
    ends=[dp.max(1).values];tail=[dp.masked_fill(~recent,-1000.).max(1).values]
    for k in range(1,L):
        a=dp+gap_penalty*ix;pool=F.max_pool1d(F.pad(a[:,:-1,None].transpose(1,2),(max_gap,0),value=-1000.),max_gap,stride=1)[:,0]
        dp=(pool-gap_penalty*(ix-1)+z[:,:,k]).masked_fill(~tm,-1000.);ends.append(dp.max(1).values);tail.append(dp.masked_fill(~recent,-1000.).max(1).values)
    full=torch.stack(ends,1).gather(1,(q_lengths-1)[:,None])[:,0]/q_lengths;end=torch.stack(tail,1).gather(1,(q_lengths-1)[:,None])[:,0]/q_lengths
    tok=z.max(1).values;weak=tok.masked_fill(~qm,1000.).min(1).values
    return torch.stack([end,full,weak,end-full],1)
class RecentQueryMatcher(QueryMatcher):
    def __init__(self,dim=48,max_gap=16,last_frames=24):
        super().__init__(dim,max_gap);self.recent_head=nn.Linear(4,1);self.last_frames=last_frames
        with torch.no_grad():self.recent_head.weight.copy_(torch.tensor([[.8,.1,.2,.2]]));self.recent_head.bias.fill_(-1.)
    def recent(self,h,lengths,q,ql):
        e=F.normalize(self.text(q),dim=-1,eps=1e-6);sim=8.*torch.bmm(h,e.transpose(1,2))
        return self.recent_head(recent_features(sim,lengths,ql,self.last_frames,self.max_gap)).squeeze(-1)
    def forward(self,x,lens,full,fl,pre,pl,body,bl):
        h=self.encode(x)
        return torch.stack([self.query(h,lens,full,fl),self.query(h,lens,pre,pl),self.query(h,lens,body,bl),self.recent(h,lens,full,fl)],1)
