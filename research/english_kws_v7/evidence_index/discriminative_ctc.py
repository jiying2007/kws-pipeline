"""Ordinary-word CTC contrast for open-set research, not a wake acceptance gate."""
import numpy as np
from temporal_relation import marginal_ctc

def contrastive_ctc(logp,positive,negative,margin=.2,weight=1.):
    """Positive CTC plus softplus margin on alternative-vs-own log mass per tick.
    Target contracts must be disjoint, both fully reachable. Equal unique path prior.
    """
    p=np.asarray(logp,dtype=np.float64)
    a,b={tuple(x) for x in positive},{tuple(x) for x in negative}
    if not a or not b or a&b or len(a)!=len(positive) or len(b)!=len(negative):
        raise ValueError('overlapping/duplicate contracts')
    if not np.isfinite(margin) or margin<0 or not np.isfinite(weight) or weight<0:
        raise ValueError('invalid margin or weight')
    u,du=marginal_ctc(p,positive,reference_length=1)
    v,dv=marginal_ctc(p,negative,reference_length=1)
    length=min(len(x) for x in positive);gap=(u-v)/len(p)+margin
    penalty=float(np.logaddexp(0.,gap))
    coeff=np.exp(-np.logaddexp(0.,-gap))
    return u/length+weight*penalty,du/length+weight*coeff*(du-dv)/len(p)

def contract_log_mass_per_tick(logp,paths):
    """Exact uniform complete-path CTC log mass per tick; unreachable paths
    retain prior mass zero. Not a calibrated rejection probability.
    """
    p=np.asarray(logp,dtype=np.float64)
    if p.ndim!=2 or min(p.shape)<1 or not np.isfinite(p).all() or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0):
        raise ValueError('invalid normalized log posterior')
    if not paths or len(set(map(tuple,paths)))!=len(paths):
        raise ValueError('empty or duplicate paths')
    vals=[]
    for y in paths:
        if not y or any(not isinstance(k,(int,np.integer)) or k<=0 or k>=p.shape[1] for k in y):
            raise ValueError('invalid phoneme path')
        if len(p)<len(y)+sum(a==b for a,b in zip(y,y[1:])):
            vals.append(-np.inf);continue
        lab=np.zeros(2*len(y)+1,dtype=int);lab[1::2]=y
        prev=np.full(len(lab),-np.inf);prev[:2]=p[0,lab[:2]]
        sk=np.zeros(len(lab),bool);sk[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
        for row in p[1:]:
            prev=row[lab]+np.logaddexp(np.logaddexp(prev,np.r_[-np.inf,prev[:-1]]),
                   np.where(sk,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf))
        vals.append(np.logaddexp(prev[-1],prev[-2]))
    return float((np.logaddexp.reduce(vals)-np.log(len(paths)))/len(p))

def position_log_compatibility(logp,path):
    """Equalized expected log support per ordered phone position.
    Posterior is forced by the reference; not independent phonetic labeling.
    Repeated phone positions remain distinct.
    """
    from position_contrast import position_weights
    p=np.asarray(logp,dtype=np.float64)
    if p.ndim!=2 or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0):
        raise ValueError('invalid normalized log posterior')
    w=position_weights(p,path)
    return np.sum(w*p[:,list(path)],axis=0)
