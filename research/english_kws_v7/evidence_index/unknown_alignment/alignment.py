"""Exact constrained monotone CTC state posterior, nuisance labels folded into
non-emission (not silence). Forced sequence posterior is not dense truth.
"""
import numpy as np
from scipy.special import logsumexp

def align(logp,seq,nuisance,allowed):
    p=np.asarray(logp,float);q=list(seq);T,C=p.shape;L=len(q)
    if not L or T<1 or np.asarray(allowed).shape!=(T,L) or not np.isfinite(p).all() or set(q)&set(nuisance):raise ValueError('alignment inputs')
    E=np.empty((T,2*L+1));E[:,::2]=logsumexp(p[:,nuisance],axis=1)[:,None]
    E[:,1::2]=np.where(allowed,p[:,q],-np.inf)
    S=E.shape[1];prev=[[j]+([j-1]if j else [])+([j-2]if j>=3 and j%2 and q[j//2]!=q[j//2-1] else [])for j in range(S)]
    succ=[[j for j in range(S)if i in prev[j]]for i in range(S)]
    A=np.full_like(E,-np.inf);A[0,:2]=E[0,:2]
    for t in range(1,T):
        a=A[t-1];a1=np.r_[-np.inf,a[:-1]];a2=np.r_[[-np.inf]*2,a[:-2]]
        skip=np.array([j>=3 and j%2 and q[j//2]!=q[j//2-1]for j in range(S)])
        A[t]=E[t]+np.logaddexp(np.logaddexp(a,a1),np.where(skip,a2,-np.inf))
    z=float(np.logaddexp(A[-1,-1],A[-1,-2]))
    if not np.isfinite(z):return z,None,float(E[:,0].sum())
    B=np.full_like(E,-np.inf);B[-1,-2:]=0
    for t in range(T-2,-1,-1):
        a=B[t+1]+E[t+1];a1=np.r_[a[1:],-np.inf];a2=np.r_[a[2:],[-np.inf]*2]
        B[t]=np.logaddexp(np.logaddexp(a,a1),np.where(np.r_[skip[2:],[False,False]],a2,-np.inf))
    g=np.exp(A+B-z)
    if not np.allclose(g.sum(1),1,atol=1e-6):raise ValueError('posterior sum')
    return z,g[:,1::2],float(E[:,0].sum())

def mask_body(y,body_span):
    y=np.array(y,copy=True);clock=(np.arange(len(y))+1)*160-640;s,e=body_span;inside=(clock>=s)&(clock<e)
    y[inside,39]=0
    return y

def teacher_add(y,original,body_span,labels,centers,post,direct):
    """Only return positive evidence to ambiguous nominal in-body mass.
    Fixed cutoffs direct>=.2, constrained occupancy>=.7; no extrapolation across
    teacher frames. Outside body and prior known phone mass stay identical."""
    y=np.array(y,copy=True);c=(np.arange(len(y))+1)*160-640;s,e=body_span
    for j,t in enumerate(c):
        if not s<=t<e or original[j,39]<=0:continue
        if not len(centers):continue
        k=int(np.argmin(abs(centers-t)))
        if abs(centers[k]-t)>160:continue
        i=int(post[k].argmax())
        if post[k,i]>=.7 and direct[k,i]>=.2:
            # An original unknown region is fully masked, not a gap.
            if original[j].sum()>0:y[j,labels[i]]+=original[j,39]*post[k,i]
    return y
