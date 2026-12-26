"""Training-only temporal context adapter; never add future frames to inference.

An auxiliary readout can match an offline teacher's context during training.
The frozen student inference graph remains causal. The adapter and all of its
parameters must be discarded at export. This is not proof of improved KWS.
"""
import numpy as np

def context_mean(h,radius,direction):
    a=np.asarray(h,dtype=float)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or radius<1 or direction not in ('past','future'):
        raise ValueError('invalid temporal context')
    T=len(a);bounds=[]
    for t in range(T):
        lo,hi=(max(0,t-radius),t) if direction=='past' else (t+1,min(T,t+radius+1))
        bounds.append((lo,hi))
    out=np.zeros_like(a)
    for t,(lo,hi) in enumerate(bounds):
        if hi>lo:out[t]=a[lo:hi].mean(0)
    return np.c_[a,out],bounds

def context_mean_backward(g,bounds):
    a=np.asarray(g,dtype=float)
    if a.ndim!=2 or a.shape[1]%2 or len(bounds)!=len(a) or not np.isfinite(a).all():
        raise ValueError('invalid gradient')
    H=a.shape[1]//2;out=a[:,:H].copy()
    for t,(lo,hi) in enumerate(bounds):
        if not 0<=lo<=hi<=len(a):raise ValueError('invalid bounds')
        if hi>lo:out[lo:hi]+=a[t,H:]/(hi-lo)
    return out

def temporal_cosine_loss(h,teacher,mask,lag=4,epsilon=1e-5):
    """Pairwise causal-history topology loss, normalized cosine and exact gradient.
    The teacher may be offline; only the student relation uses history. Pairs
    include valid (earlier,later) positions with distance <= lag. No future
    features enter the student encoder or inference; no target class labels.
    """
    x=np.asarray(h,dtype=float);y=np.asarray(teacher,dtype=float);k=np.asarray(mask,dtype=bool)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or k.shape!=(len(x),) or lag<1 or epsilon<=0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('invalid relation')
    n=np.sqrt(np.sum(x*x,1)+epsilon);m=np.sqrt(np.sum(y*y,1)+epsilon)
    u=x/n[:,None];v=y/m[:,None];g=np.zeros_like(u);loss=0.;count=0
    for d in range(1,lag+1):
        i=np.flatnonzero(k[:-d]&k[d:]) if d<len(x) else np.array([],dtype=int);j=i+d
        if not len(i):continue
        e=np.sum(u[i]*u[j],1)-np.sum(v[i]*v[j],1)
        loss+=float(e@e);count+=len(i)
        np.add.at(g,i,2*e[:,None]*u[j]);np.add.at(g,j,2*e[:,None]*u[i])
    if not count:raise ValueError('no valid temporal pairs')
    g/=count
    return loss/count,(g-u*np.sum(g*u,1)[:,None])/n[:,None]
