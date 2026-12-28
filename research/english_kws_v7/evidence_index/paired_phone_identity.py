"""Auxiliary occurrence-local CTC identity and matched rival discrimination.
The reference is ordinary synthetic intent only; not independent phone truth.
"""
import numpy as np
from numpy_native_trainability import ctc_loss_gradient,logsoftmax

def paired_identity(logits,correct,rival,rank_weight=0.):
    z=np.asarray(logits,float)
    if z.ndim!=2 or not len(z)or not np.isfinite(z).all()or not np.isfinite(rank_weight)or rank_weight<0:raise ValueError('invalid phone logits')
    a=np.asarray(correct);b=np.asarray(rival)
    if np.array_equal(a,b):raise ValueError('rival must differ from intended phones')
    p=logsoftmax(z);l,g=ctc_loss_gradient(p,a);r,h=ctc_loss_gradient(p,b)
    T=len(z);d=(l-r)/max(len(a),len(b));loss=l/T
    out=g/T
    if rank_weight:
        loss+=rank_weight*np.logaddexp(0,d);out+=rank_weight*np.exp(-np.logaddexp(0,-d))*(g-h)/max(len(a),len(b))
    return float(loss),out,dict(correct_nll=float(l),rival_nll=float(r),rank=bool(l<r),log_odds=float(r-l))
