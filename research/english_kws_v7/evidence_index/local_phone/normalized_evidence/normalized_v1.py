"""Historical frozen-shadow preflight formula, retained for exact reproduction.
Superseded for float32 zero-residual parity by normalized.py.
"""
import torch
from torch.nn import functional as F
MODES=('trunk','raw','joint','factor')
def odds(lp):
    return lp-torch.log1p(-lp.exp().clamp(max=1-1e-6))
def shadows(z,delta):
    lp=F.log_softmax(z,dim=-1)
    joint=F.log_softmax(torch.cat((z[...,:39]+delta,z[...,39:]),dim=-1),dim=-1)
    gate=torch.logsumexp(lp[...,:39],dim=-1,keepdim=True)
    cond=F.log_softmax(z[...,:39]+delta,dim=-1)
    factor=torch.cat((gate+cond,lp[...,39:]),dim=-1)
    old=odds(lp[...,:39])
    return {'trunk':(lp,old),'raw':(None,old+delta),
            'joint':(joint,odds(joint[...,:39])),
            'factor':(factor,odds(factor[...,:39]))}
