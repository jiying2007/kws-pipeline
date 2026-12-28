"""Frozen acoustic start/end residual; no labels or oracle at inference."""
import numpy as np

def endpoint_features(h,width,mode):
    h=np.asarray(h,float)
    if h.ndim!=2 or not len(h) or width<1 or not np.isfinite(h).all():raise ValueError("bad hidden lattice")
    t=np.arange(len(h))[:,None];a=np.arange(width)[None,:]
    start=h[np.maximum(t-a,0)];end=np.broadcast_to(h[:,None,:],start.shape)
    ind=np.ones((*start.shape[:2],1))
    if mode=="bias":return ind
    if mode=="start":return np.concatenate((start,ind),-1)
    if mode=="end":return np.concatenate((end,ind),-1)
    if mode=="joint":return np.concatenate((start,end,ind),-1)
    raise ValueError("unknown mode")

def fit_offset(x,z,y,w,l2=.05,steps=20):
    x,z,y,w=map(lambda v:np.asarray(v,float),(x,z,y,w))
    if x.ndim!=2 or any(v.shape!=(len(x),) for v in (z,y,w)) or not all(np.isfinite(v).all() for v in (x,z,y,w)) or np.any(w<0) or not w.sum()>0 or not np.all((y==0)|(y==1)) or l2<=0:raise ValueError("invalid fit")
    w=w/w.sum();b=np.zeros(x.shape[1]);curve=[]
    def obj(b):
        v=z+x@b
        return float(w@(np.logaddexp(0,v)-y*v)+.5*l2*(b@b))
    for k in range(steps):
        v=z+x@b;p=np.exp(-np.logaddexp(0,-v));g=x.T@(w*(p-y))+l2*b
        A=(x.T*(w*p*(1-p)))@x+l2*np.eye(len(b));d=np.linalg.solve(A,g);a=1.;old=obj(b)
        while a>2**-20 and obj(b-a*d)>old:a*=.5
        if a<=2**-20:break
        b-=a*d;curve.append(obj(b))
        if np.linalg.norm(a*d)<1e-8:break
    return b,curve

def correct(z,h,b,mode):
    z=np.asarray(z,float);b=np.asarray(b,float)
    if z.ndim!=3 or z.shape[0]!=len(h) or np.isnan(z).any() or np.isposinf(z).any():raise ValueError("invalid lattice")
    x=endpoint_features(h,z.shape[1],mode)
    if z.ndim!=3 or z.shape[0]!=len(h) or b.shape!=(x.shape[-1],) or not np.isfinite(b).all():raise ValueError("invalid correction")
    return z+(x@b)[:,:,None]


def witness_stages(z,valid,role):
    """Nested same-window availability, strictly correct rank, positive odds.
    The valid mask comes from a declared diagnostic boundary contract.
    No eligible interval is a miss, never removed from the denominator.
    """
    z=np.asarray(z,float);valid=np.asarray(valid,bool)
    if z.ndim!=3 or z.shape[-1]!=2 or valid.shape!=z.shape[:2] or role not in (0,1) or np.isnan(z).any() or np.isposinf(z).any():raise ValueError("invalid witness")
    eligible=valid&np.isfinite(z[:,:,role])
    rank=eligible&(z[:,:,role]>z[:,:,1-role])
    above=rank&(z[:,:,role]>0)
    return tuple(bool(a.any()) for a in (eligible,rank,above))
