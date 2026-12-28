"""Exact anchored CTC path masses for a phone-neighborhood verifier.
No keyword-specific threshold or acoustic truth assumed.
"""
import numpy as np

def anchored_masses(logp,paths,gap=8):
    """Batch equal-length paths; first/last frame nonblank, internal blank run <=gap.
    Different paths represent distinct collapsed outputs. Returns individual log masses.
    """
    p=np.asarray(logp,float);y=np.asarray(paths,dtype=int)
    if p.ndim!=2 or not len(p) or not np.isfinite(p).all() or y.ndim!=2 or min(y.shape)<1 or np.any((y<1)|(y>=p.shape[1])) or not isinstance(gap,int) or gap<1 or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0):
        raise ValueError('invalid anchored path batch')
    if len(set(map(tuple,y)))!=len(y):raise ValueError('duplicate paths')
    N,L=y.shape
    phone=np.full((N,L),-np.inf);phone[:,0]=p[0,y[:,0]]
    b=np.full((N,L-1,gap),-np.inf);skip=y[:,1:]!=y[:,:-1]
    for row in p[1:]:
        v=np.full_like(phone,-np.inf)
        if L>1:v[:,1:]=np.logaddexp(np.where(skip,phone[:,:-1],-np.inf),np.logaddexp.reduce(b,axis=-1))
        new=row[y]+np.logaddexp(phone,v)
        if L>1:
            nb=np.empty_like(b);nb[:,:,0]=row[0]+phone[:,:-1];nb[:,:,1:]=row[0]+b[:,:,:-1];b=nb
        phone=new
    return phone[:,-1].copy()

def edit_neighbors(path,classes,allowed=(),insertion=True):
    """Deterministic distinct 1-edit candidates excluding all declared valid paths."""
    y=tuple(path);p=set(map(tuple,allowed))|{y}
    if not y or any(not isinstance(k,(int,np.integer)) or not 1<=k<classes for k in y):raise ValueError('bad reference')
    sub={y[:i]+(k,)+y[i+1:] for i in range(len(y)) for k in range(1,classes) if k!=y[i]}
    dele={y[:i]+y[i+1:] for i in range(len(y)) if len(y)>1}
    ins={y[:i]+(k,)+y[i:] for i in range(len(y)+1) for k in range(1,classes)} if insertion else set()
    return {k:sorted(v-p) for k,v in [('sub',sub),('del',dele),('ins',ins)]}

def alternatives_from_confusion(counts,phone,k,known=()):
    a=np.asarray(counts,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all() or np.any(a<0) or not 1<=phone<len(a) or not isinstance(k,int) or k<1 or k>=len(a)-1:raise ValueError('bad confusion')
    if any(not isinstance(i,(int,np.integer)) or not 1<=i<len(a) or i==phone for i in known):raise ValueError('invalid known foil')
    if not a[phone].sum()>0:raise ValueError('unsupported train phone')
    other=sorted((i for i in range(1,len(a)) if i!=phone),key=lambda i:(-a[phone,i],i))
    return sorted(set(other[:k])|set(known))

def shared_focal_margin(logp,weight,positive,negative,margin=.5):
    """Relative local log odds at a frozen shared temporal support; exact logit gradient."""
    p=np.asarray(logp,float);w=np.asarray(weight,float)
    if p.ndim!=2 or w.shape!=(len(p),) or not np.isfinite(p).all() or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1,atol=1e-8) or not 0<positive<p.shape[1] or not 0<negative<p.shape[1] or positive==negative or not np.isfinite(margin) or margin<0:raise ValueError('bad focal contract')
    # Log-normalizer cancels because both hypotheses use all identical weights.
    v=float(w@(p[:,positive]-p[:,negative]));z=margin-v
    d=np.zeros_like(p);s=float(np.exp(-np.logaddexp(0.,-z)))
    d[:,positive]=-s*w;d[:,negative]=s*w
    return float(np.logaddexp(0,z)),d
