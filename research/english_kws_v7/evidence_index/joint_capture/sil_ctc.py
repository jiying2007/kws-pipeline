"""Sparse CTC with independent speech/non-speech and explicit SIL (not blank)."""
import torch
from torch import nn
from torch.nn import functional as F
class SilCTC(nn.Module):
    def __init__(self,dim=96,hidden=64):
        super().__init__()
        self.phone=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,39))
        self.gates=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,3))
    def forward(self,x):
        q=self.phone(x);s,e,u=self.gates(x).unbind(-1)
        b=torch.logaddexp(F.logsigmoid(s)+F.logsigmoid(-e),F.logsigmoid(-s)+F.logsigmoid(-u))
        p=F.logsigmoid(s)+F.logsigmoid(e)
        sil=F.logsigmoid(-s)+F.logsigmoid(u)
        return torch.cat([b[...,None],p[...,None]+F.log_softmax(q,-1),sil[...,None]],-1),q,s,e,u

def variants(q):
    if not q or any(not 0<t<40 for t in q): raise ValueError("phone-only nonempty query")
    return [q,[40]+q,q+[40],[40]+q+[40]]

def denominator(lp, lengths, weights):
    """Exact scaled DP; weights paid only on new collapsed nonblank symbols."""
    p=lp.double().exp();w=weights.double()
    a=torch.zeros_like(p[:,0]);a[:,0]=1
    z=torch.zeros_like(a[:,0]); C=p.shape[-1]
    for i in range(p.shape[1]):
        total=a.sum(-1,keepdim=True)
        pred=torch.cat([total,a[:,1:]+(total-a[:,1:]).clamp_min(0)*w[1:]],-1)
        b=pred*p[:,i];v=b.sum(-1)
        valid=i<lengths
        z=z+torch.where(valid,v.log(),0)
        a=torch.where(valid[:,None],b/v[:,None],a)
    return z

def numerator(lp,lengths,queries,weights):
    """Exact disjoint collapsed-path union; background target exactly [SIL]."""
    seq=[];rows=[];group=[]
    for i,q in enumerate(queries):
        vs=[[40]] if q==[40] else variants(q)
        for v in vs:
            if len(v)+sum(a==b for a,b in zip(v,v[1:]))>int(lengths[i]):raise ValueError("infeasible sequence")
            seq.append(v);rows.append(i);group.append(i)
    yl=torch.tensor([len(v) for v in seq],dtype=torch.long)
    tgt=torch.tensor([t for v in seq for t in v],dtype=torch.long)
    p=lp[rows].transpose(0,1).contiguous()
    raw=-F.ctc_loss(p,tgt,lengths[rows],yl,blank=0,reduction='none',zero_infinity=False).double()
    offset=torch.stack([weights[v].log().sum() for v in seq])
    weighted=raw+offset
    return torch.stack([torch.logsumexp(raw[[j for j,g in enumerate(group) if g==i]],0) for i in range(len(queries))]),torch.stack([torch.logsumexp(weighted[[j for j,g in enumerate(group) if g==i]],0) for i in range(len(queries))])
