"""A normalized 40-class CTC emission with separate phone identity and emission probability."""
import torch
from torch import nn
from torch.nn import functional as F
class FactorizedHead(nn.Module):
    def __init__(self,dim=96,hidden=64,phones=39):
        super().__init__();self.phone=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,phones));self.emit=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,1))
    def forward(self,x):
        q=self.phone(x);e=self.emit(x).squeeze(-1);lp=torch.cat([F.logsigmoid(-e)[...,None],F.logsigmoid(e)[...,None]+F.log_softmax(q,-1)],-1)
        return lp,q,e
def sparse_loss(q,e,tokens,flags):
    """Tokens: 0 unknown else 1..39. Flags: -1 unknown, 0 blank, 1 emit.
    Positive and negative emission means separate; unknown frames are never blank labels.
    """
    pos=tokens>0;ep=flags==1;en=flags==0
    p=F.cross_entropy(q[pos],tokens[pos]-1)if pos.any()else q.sum()*0
    a=F.softplus(-e[ep]).mean()if ep.any()else e.sum()*0
    b=F.softplus(e[en]).mean()if en.any()else e.sum()*0
    return p,a,b

class StudentHead(nn.Module):
    """Causal raw-context readout with an explicit projected representation adapter."""
    def __init__(self,dim=96,hidden=128):
        super().__init__();self.adapter=nn.Sequential(nn.Linear(dim,hidden),nn.SiLU(),nn.Linear(hidden,dim));self.head=FactorizedHead(dim)
    def representation(self,x):return self.adapter(x)
    def forward(self,x):return self.head(self.representation(x))
