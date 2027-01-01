"""Causal full-lexical query classifier; optional boundary-state auxiliary.
No source, actual role, actual follower, timestamps, or phrase ID at inference.
"""
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
PHONES="AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
MAX=8
def query(phones,extension,role):
    # Both candidate order and suffix order explicitly represented; no arbitrary family ID.
    q=np.zeros((MAX+3,len(PHONES)+1),np.float32)
    for a,offset,limit in [(phones,0,MAX),(extension,MAX,3)]:
        if not 0<len(a)<=limit:raise ValueError("query length")
        for i in range(limit):
            q[offset+i,PHONES.index(a[i].rstrip("012")) if i<len(a) else len(PHONES)]=1
    return np.r_[q.ravel(),np.float32(role)].astype(np.float32)
DIM=(MAX+3)*(len(PHONES)+1)+1
class Block(nn.Module):
    def __init__(self,n,d):
        super().__init__();self.d=d;self.dw=nn.Conv1d(n,n,3,dilation=d,groups=n);self.pw=nn.Conv1d(n,n,1);self.norm=nn.LayerNorm(n)
    def forward(self,x):
        y=self.pw(self.dw(F.pad(x,(2*self.d,0))));return x+F.relu(self.norm(y.transpose(1,2)).transpose(1,2))
class Joint(nn.Module):
    def __init__(self,n=48):
        super().__init__();self.inp=nn.Conv1d(40,n,1);self.blocks=nn.Sequential(*(Block(n,d)for d in (1,2,4,8,16,32)))
        self.q=nn.Sequential(nn.Linear(DIM,n),nn.ReLU(),nn.Linear(n,n))
        self.out=nn.Sequential(nn.Linear(3*n,n),nn.ReLU(),nn.Linear(n,6))
    def forward(self,x,q):
        a=self.blocks(F.relu(self.inp(x.transpose(1,2)))).transpose(1,2)
        # (batch, queries, time, channels); shared acoustic computation.
        b=self.q(q);ae=a[:,None].expand(-1,b.shape[1],-1,-1);be=b[:,:,None].expand(-1,-1,a.shape[1],-1)
        return self.out(torch.cat((ae,be,ae*be),-1))
def state(role,onset,ambiguous):
    # 0 absent, 1 coda-only, 2 onset-only, 3 both, 4 unresolved.
    if ambiguous:return 4
    return role+2*onset
