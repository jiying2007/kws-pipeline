"""Phone residual evidence: raw, jointly normalized, or gated by unmodified trunk.
The outputs are evidence, not calibrated event probabilities.
"""
import torch
from torch.nn import functional as F
from bottleneck import Evidence

MODES=('trunk','raw','joint','factor')
def odds(lp):
    # Consistent with historical evidence clamp.
    return lp-torch.log1p(-lp.exp().clamp(max=1-1e-6))

def shadows(z,delta):
    lp=F.log_softmax(z,dim=-1)
    # Log-domain correction relative to original normalization; zero delta gives
    # bit-exact lp (including finite precision), unlike re-normalizing from scratch.
    raw_joint=lp+torch.cat((delta,torch.zeros_like(lp[...,39:])),dim=-1)
    joint=raw_joint-(torch.logsumexp(raw_joint,dim=-1,keepdim=True)-torch.logsumexp(lp,dim=-1,keepdim=True))
    # Gate residual only changes conditional identity. Removing its mean is an
    # exact gauge operation in real arithmetic and reduces common-shift rounding.
    centered=delta-delta.mean(dim=-1,keepdim=True)
    raw_phone=lp[...,:39]+centered
    fact_phone=raw_phone-(torch.logsumexp(raw_phone,dim=-1,keepdim=True)-torch.logsumexp(lp[...,:39],dim=-1,keepdim=True))
    factor=torch.cat((fact_phone,lp[...,39:]),dim=-1)
    old=odds(lp[...,:39])
    return {'trunk':(lp,old),'raw':(None,old+delta),
            'joint':(joint,odds(joint[...,:39])),
            'factor':(factor,odds(factor[...,:39]))}

class NormalizedEvidence(Evidence):
    def __init__(self,trunk,mode):
        super().__init__(trunk)
        if mode not in ('raw','joint','factor'):raise ValueError(mode)
        self.mode=mode
    def forward(self,x):
        z,h=self.trunk(x,return_hidden=True)
        lp=F.log_softmax(z,dim=-1)
        p,e=shadows(z,2*torch.tanh(self.residual(h)))[self.mode]
        # Preserve same trunk CE auxiliary loss across all arms.
        return lp,e
