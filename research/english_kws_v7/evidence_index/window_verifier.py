"""Compact second-stage features from the same causal student window.
No teacher is used at inference. Candidate scores must be finite and exactly
coincident in age; query path states include explicit two boundary states."""
import numpy as np
from state_balanced_query import hard_path

def verify_features(local,query_value,ctc_value,phones):
    x=np.asarray(local,dtype=float)
    if x.ndim!=2 or x.shape[1]!=phones+2 or len(x)<x.shape[1] or not np.isfinite(x).all()or not np.isfinite([query_value,ctc_value]).all()or phones<1:raise ValueError('bad verifier window')
    path,_=hard_path(x);counts=np.bincount(path,minlength=x.shape[1])
    means=np.bincount(path,weights=x[np.arange(len(x)),path],minlength=x.shape[1])/counts
    core=means[1:-1]
    return np.array([query_value,ctc_value,len(x)/phones,core.mean(),core.min(),core[-1],min(means[0],means[-1]),core.std()],float)

def verifier_logits(x,w):
    a=np.asarray(x,dtype=float)
    if 'hidden_w' in w:return np.tanh(a@w['hidden_w']+w['hidden_b'])@w['out_w']+w['out_b']
    return a@w['out_w']+w['out_b']
