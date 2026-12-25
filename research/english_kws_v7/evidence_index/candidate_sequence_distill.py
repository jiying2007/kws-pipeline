"""Exact CTC finite candidate-group distribution distillation.

Each candidate is a disjoint set of complete CTC label sequences. Normalize
over reachable candidates only, never imply whole-language normalization.
All objectives are on logit gradients, no frame alignment needed.
"""
import numpy as np
from numpy_native_trainability import ctc_loss_gradient

def candidate_support(paths, ticks, classes):
    if type(ticks) is not int or ticks<1 or type(classes) is not int or classes<2 or len(paths)<2:raise ValueError('invalid candidate dimensions')
    out=[];seen=set()
    for group in paths:
        if not group:raise ValueError('empty candidate')
        y=[]
        for a in group:
            a=tuple(a)
            if not a or any(not isinstance(k,(int,np.integer))or k<=0 or k>=classes for k in a)or a in seen:raise ValueError('invalid or overlapping candidate paths')
            seen.add(a)
            if len(a)+sum(x==z for x,z in zip(a,a[1:]))<=ticks:y.append(a)
        out.append(y)
    return out

def candidate_distribution(logp,paths,temperature=1.):
    p=np.asarray(logp,dtype=float)
    if p.ndim!=2 or not np.isfinite(p).all()or not np.isfinite(temperature)or temperature<=0 or not np.allclose(np.logaddexp.reduce(p,axis=-1),0,atol=1e-6,rtol=0):raise ValueError('invalid posterior or temperature')
    reachable=candidate_support(paths,len(p),p.shape[1]);scores=np.full(len(paths),-np.inf);grads=np.zeros((len(paths),*p.shape))
    for i,ys in enumerate(reachable):
        if not ys:continue
        a=[ctc_loss_gradient(p,y)for y in ys];z=np.array([-v[0]for v in a]);m=np.logaddexp.reduce(z)
        scores[i]=m;grads[i]=sum(w*v[1]for w,v in zip(np.exp(z-m),a))
    mask=np.isfinite(scores)
    if mask.sum()<2:raise ValueError('fewer than two reachable candidates')
    s=scores/temperature;lp=s-np.logaddexp.reduce(s);return lp,scores,grads,mask

def candidate_kl(logp,paths,target,temperature=1.):
    """KL(target || normalized finite candidate masses) and exact logit gradient."""
    lp,scores,g,mask=candidate_distribution(logp,paths,temperature)
    q=np.asarray(target,dtype=float)
    if q.shape!=lp.shape or not np.isfinite(q).all()or (q<0).any()or not np.isclose(q.sum(),1,atol=1e-10,rtol=0)or np.any(q[~mask]!=0):raise ValueError('invalid teacher support')
    nonzero=q>0;loss=float(np.sum(q[nonzero]*(np.log(q[nonzero])-lp[nonzero])))
    # scores are log mass, g is negative log mass derivative.
    d=np.tensordot(q-np.exp(lp),g,axes=(0,0))/temperature
    return loss,d,scores,np.exp(lp)

def absolute_candidate_kl(logp,paths,target):
    """KL including exact complement of disjoint candidate sequence masses.

    Unlike conditional KD, this penalizes collapsing total mass. The last
    teacher class represents all other collapsed sequences (not a measured
    natural false acceptance class). Candidate union must be disjoint.
    """
    _,scores,g,mask=candidate_distribution(logp,paths,1.)
    log_total=float(np.logaddexp.reduce(scores[mask]))
    if not np.isfinite(log_total)or log_total>=0:raise ValueError('candidate complement numerically inaccessible')
    other=-float(np.expm1(log_total));log_other=float(np.log(other))
    lp=np.r_[scores,log_other];q=np.asarray(target,dtype=float)
    if q.shape!=lp.shape or not np.isfinite(q).all()or (q<0).any()or not np.isclose(q.sum(),1,atol=1e-10,rtol=0)or np.any(q[:-1][~mask]!=0):raise ValueError('invalid absolute teacher support')
    valid=q>0;loss=float(np.sum(q[valid]*(np.log(q[valid])-lp[valid])))
    mass=np.exp(scores);d=np.tensordot(q[:-1]-q[-1]*mass/other,g,axes=(0,0))
    return loss,d,lp,np.exp(lp)
