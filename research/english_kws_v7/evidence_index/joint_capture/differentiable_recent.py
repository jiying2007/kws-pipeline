"""Exact differentiable CTC collapsed-substring completion probability in recent frames.
Same state and alphabet reduction as C11 kws_recent_completion_prepared; no max/forced-path proxy.
"""
import numpy as np
import torch
def compile_queries(queries,classes=40):
 B=len(queries);M=max(map(len,queries));K=max(len(set(q))+2 for q in queries)
 if not B or not M or classes<2:raise ValueError('invalid')
 raw=np.zeros((B,classes),np.int64);dest=np.zeros((B,M,K),np.int64);hit=np.zeros((B,M,K),bool);state=np.zeros((B,M),bool)
 for i,q0 in enumerate(queries):
  q0=list(map(int,q0));assert len(q0)>0 and all(0<x<classes for x in q0)
  unique=list(dict.fromkeys(q0));seq=[unique.index(x)+1 for x in q0];other=len(unique)+1
  raw[i]=other;raw[i,0]=0
  for k,x in enumerate(unique):raw[i,x]=k+1
  state[i,:len(seq)]=True
  for s in range(len(seq)):
   for c in range(1,K):
    t=seq[:s]+[c];hit[i,s,c]=len(t)==len(seq)and t==seq
    n=min(len(t),len(seq)-1)
    while n and t[-n:]!=seq[:n]:n-=1
    dest[i,s,c]=n*K+c
 return tuple(torch.from_numpy(x)for x in (raw,dest,hit,state)),M,K
def recent_probability(logp,queries,lengths=None,recent=4,compiled=None):
 """logp B,T,C normalized, lengths physical frame counts; arbitrary pre/post, contiguous collapsed substring only."""
 if logp.ndim!=3 or len(queries)!=logp.shape[0]:raise ValueError('shape')
 B,T,C=logp.shape
 if lengths is None:lengths=torch.full((B,),T,dtype=torch.long,device=logp.device)
 else:lengths=torch.as_tensor(lengths,dtype=torch.long,device=logp.device)
 if not torch.all((lengths>=1)&(lengths<=T))or recent<1:raise ValueError('length')
 (raw,dest,hit,state),M,K=compile_queries(queries,C)if compiled is None else compiled
 raw=raw.to(logp.device);dest=dest.to(logp.device);hit=hit.to(logp.device);state=state.to(logp.device)
 # True normalized probabilities; raw class reduction sums all OTHER probabilities.
 p=torch.zeros(B,T,K,device=logp.device,dtype=logp.dtype).scatter_add(2,raw[:,None,:].expand(B,T,C),logp.exp())
 # Match C11 prepared per-frame normalization, even for float32 log-softmax input.
 p=p/p.sum(-1,keepdim=True)
 dp=torch.zeros(B,M,K,device=logp.device,dtype=logp.dtype);dp[:,0,0]=1;accepted=torch.zeros(B,device=logp.device,dtype=logp.dtype)
 ix=dest[:,:,1:].reshape(B,-1)
 for t in range(T):
  a=p[:,t];total=dp.sum(2);bl=total*a[:,None,0];repeat=dp[:,:,1:]*a[:,None,1:]
  new=(total[:,:,None]-dp[:,:,1:]).clamp_min(0)*a[:,None,1:]
  take=hit[:,:,1:]&(t>=lengths-recent)[:,None,None]&(t<lengths)[:,None,None]
  inc=(new*take).sum((1,2));entered=(new*~take).reshape(B,-1)
  contrib=torch.zeros(B,M*K,device=logp.device,dtype=logp.dtype).scatter_add(1,ix,entered).reshape(B,M,K)
  nxt=torch.cat([bl[:,:,None],repeat],2)+contrib;nxt=nxt*state[:,:,None]
  dp=torch.where((t<lengths)[:,None,None],nxt,dp);accepted=accepted+inc
 return accepted
