"""Weak teacher conditional state path localization, on a completed causal window.
Scores are arbitrary state energies, not globally calibrated keyword probabilities.
Training targets are projected onto legal endpoint paths, including repeat blanks.
"""
import numpy as np

def endpoint_states(scores, phones):
    e=np.asarray(scores,dtype=float);y=np.asarray(phones)
    if (y.ndim!=1 or not len(y) or not np.issubdtype(y.dtype,np.integer) or np.any(y<=0)
        or e.ndim!=2 or e.shape[1]!=2*len(y)-1 or not np.isfinite(e).all()
        or len(e)<len(y)+np.count_nonzero(y[1:]==y[:-1])):raise ValueError('invalid endpoint state scores')
    T,S=e.shape;lab=np.zeros(S,dtype=int);lab[::2]=y
    skip=np.zeros(S,bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),-np.inf);a[0,0]=e[0,0]
    for t in range(1,T):
        v=a[t-1];one=np.full(S,-np.inf);one[1:]=v[:-1]
        two=np.full(S,-np.inf);two[2:]=v[:-2]
        a[t]=e[t]+np.logaddexp(np.logaddexp(v,one),np.where(skip,two,-np.inf))
    b=np.full((T,S),-np.inf);b[-1,-1]=0;mass=float(a[-1,-1])
    for t in range(T-2,-1,-1):
        v=b[t+1]+e[t+1];one=np.full(S,-np.inf);one[:-1]=v[1:]
        two=np.full(S,-np.inf);two[:-2]=np.where(skip[2:],v[2:],-np.inf)
        b[t]=np.logaddexp(np.logaddexp(v,one),two)
    q=np.exp(a+b-mass)
    if not np.allclose(q.sum(1),1,atol=1e-7,rtol=0):raise ValueError('bad endpoint occupancy')
    return mass,q

def legal_project(occupancy, phones, floor=1e-4):
    """Map projected weak occupancy to a realizable path distribution."""
    q=np.asarray(occupancy,dtype=float)
    if (q.ndim!=2 or not np.isfinite(q).all() or np.any(q<0)
        or not np.isfinite(floor) or floor<=0):raise ValueError('bad projected occupancy')
    return endpoint_states(np.log(q+floor),phones)[1]

def state_path_loss(scores,phones,target):
    e=np.asarray(scores,dtype=float);q=np.asarray(target,dtype=float)
    if (e.shape!=q.shape or not np.isfinite(q).all() or np.any(q<0)
        or not np.allclose(q.sum(1),1,atol=1e-7,rtol=0)):raise ValueError('bad target')
    z,p=endpoint_states(e,phones)
    return float((z-np.sum(q*e))/len(e)),(p-q)/len(e)

def context_design(phones,classes):
    """State-specific current+left+right phone codes. Blank has distinct contexts."""
    y=np.asarray(phones)
    if y.ndim!=1 or not len(y) or np.any(y<=0) or np.any(y>=classes):raise ValueError('bad query')
    S=2*len(y)-1;lab=np.zeros(S,dtype=int);lab[::2]=y
    D=np.zeros((S,3*(classes+1)),dtype=float)
    for j,k in enumerate(lab):
        i=j//2
        left=y[i-1]if j%2==0 and i else y[i]if j%2 else classes
        right=y[i+1]if i+1<len(y)else classes
        D[j,k]=1.;D[j,classes+1+left]=.5;D[j,2*(classes+1)+right]=.5
    return lab,D

def state_energies(logp,feature,phones,weights):
    p=np.asarray(logp,dtype=float);h=np.asarray(feature,dtype=float);w=np.asarray(weights,dtype=float)
    if p.ndim!=2 or h.ndim!=2 or len(p)!=len(h) or w.shape!=(h.shape[1],3*(p.shape[1]+1)):raise ValueError('bad locator shapes')
    lab,d=context_design(phones,p.shape[1])
    return p[:,lab]+h@w@d.T

def equal_branch_state(a,b,phones,rival,position):
    """Identity-neutral, equal *branch* prior over same-window state occupancy.
    Normalize each branch's time mass first; cannot favor longer-lived states.
    Both hypotheses must be legal; never select by true role."""
    if len(phones)!=len(rival) or not 0<=position<len(phones):
        raise ValueError('invalid competing paths')
    if [i for i,(u,v)in enumerate(zip(phones,rival))if u!=v]!=[position]:
        raise ValueError('not an exact single-state contrast')
    qa=endpoint_states(a,phones)[1][:,2*position]
    qb=endpoint_states(b,rival)[1][:,2*position]
    if qa.shape!=qb.shape or qa.sum()<=0 or qb.sum()<=0:raise ValueError('invalid branch support')
    return .5*(qa/qa.sum()+qb/qb.sum())
