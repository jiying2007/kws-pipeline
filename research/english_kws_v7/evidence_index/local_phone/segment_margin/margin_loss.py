"""Absolute per-native-segment evidence and reciprocal critical-phone margin.
No claim that native marks equal human alignment; ambiguous boundary ignored.
"""
import torch,numpy as np
from torch.nn import functional as F
def loss_for_segments(e,plans):
    pos=[];crit=[];pv=[];fv=[]
    for j,rows in enumerate(plans):
        for mask,p,q,is_crit in rows:
            if not mask.any():continue
            v=e[j,:len(mask)][torch.as_tensor(mask,device=e.device)].mean(0);p0=v[p];pos.append(F.softplus(1-p0))
            if is_crit:
                f0=v[q];crit.append((F.softplus(1+f0)+F.softplus(1-(p0-f0)))/2);pv.append(p0.detach());fv.append(f0.detach())
    zero=e.sum()*0
    a=torch.stack(pos).mean()if pos else zero;b=torch.stack(crit).mean()if crit else zero
    return (a+b)/2,a,b,len(pos),len(crit),float(torch.stack(pv).mean())if pv else 0.,float(torch.stack(fv).mean())if fv else 0.
