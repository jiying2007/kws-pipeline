"""Causal finite-history audio/text matching with normalized speech competition."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
WINDOWS=(24,40,56,72,96,112) # 20ms acoustic frames; released per 4 frames
BINS=8

def pooled_windows(x,ends,lengths,bins=BINS):
    """End indices inclusive; no padding/future. Piecewise contiguous, nonempty bin means."""
    x=np.asarray(x,dtype=np.float32);ends=np.asarray(ends,dtype=np.int64);lengths=np.asarray(lengths,dtype=np.int64)
    if x.ndim!=2 or ends.ndim!=1 or ends.shape!=lengths.shape or np.any(lengths<bins)or np.any(ends>=len(x))or np.any(ends-lengths+1<0):raise ValueError('invalid window')
    cs=np.concatenate([np.zeros((1,x.shape[1]),np.float64),np.cumsum(x,dtype=np.float64,axis=0)])
    offsets=(lengths[:,None]*np.arange(bins+1)[None,:])//bins
    ix=ends[:,None]-lengths[:,None]+1+offsets
    return ((cs[ix[:,1:]]-cs[ix[:,:-1]])/np.diff(ix,axis=1)[...,None]).astype(np.float32)

def logit_from_logprob(p):
    # p strictly negative via log_sigmoid; stable log(1-exp(p)) in tail and near zero.
    p=p.clamp(max=-1e-7)
    return p-torch.log(-torch.expm1(p))

def speech_match_logit(query_logit,speech_logit):
    """P(match)=σ(speech)*σ(query); other and nonspeech are disjoint complement."""
    return logit_from_logprob(F.logsigmoid(query_logit)+F.logsigmoid(speech_logit))

class WindowMatch(nn.Module):
    def __init__(self,dim=96,hidden=48,out=32):
        super().__init__()
        self.audio_in=nn.Linear(dim,hidden);self.audio_gru=nn.GRU(hidden,hidden,batch_first=True)
        self.audio_out=nn.Linear(hidden*2,out)
        self.text_emb=nn.Embedding(40,hidden,padding_idx=0);self.text_gru=nn.GRU(hidden,hidden,batch_first=True)
        self.text_out=nn.Linear(hidden*2,out)
        self.speech=nn.Linear(hidden*2,1)
        self.log_scale=nn.Parameter(torch.tensor(2.3));self.bias=nn.Parameter(torch.tensor(-2.))
    def audio(self,x):
        z,_=self.audio_gru(F.silu(self.audio_in(x)));s=torch.cat([z[:,-1],z.mean(1)],-1)
        return F.normalize(self.audio_out(s),dim=-1),self.speech(s).squeeze(-1)
    def text(self,t):
        mask=t>0;n=mask.sum(-1).clamp_min(1);z,_=self.text_gru(self.text_emb(t));v=torch.cat([z[torch.arange(len(z),device=z.device),n-1],(z*mask[...,None]).sum(1)/n[:,None]],-1)
        return F.normalize(self.text_out(v),dim=-1)
    def score(self,a,s,b):
        q=a@b.T*self.log_scale.exp().clamp(max=40)+self.bias
        return speech_match_logit(q,s[:,None])

def multi_positive_nce(logits,positive,valid):
    """Ignore ambiguous pairs and rows without a confirmed positive; positive sum not arbitrary diagonal."""
    if logits.shape!=positive.shape or logits.shape!=valid.shape or torch.any(positive&~valid):raise ValueError('invalid masks')
    use=positive.any(1)&(valid&~positive).any(1)
    if not use.any():return logits.sum()*0
    l=logits[use];p=positive[use];v=valid[use]
    return (torch.logsumexp(l.masked_fill(~v,-torch.inf),1)-torch.logsumexp(l.masked_fill(~p,-torch.inf),1)).mean()
