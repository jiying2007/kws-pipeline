"""CTC transition event marginals and bounded transition feature diagnostics.

A phone entry is first entry to each ordered non-blank CTC state. It is NOT
an observed physical phone boundary. Adjacent repeated phones must cross blank.
"""
import numpy as np

def entry_marginals(logp,path):
    p=np.asarray(logp,dtype=np.float64);y=np.asarray(path)
    if p.ndim!=2 or p.shape[0]<1 or y.ndim!=1 or not len(y) or y.dtype.kind not in 'iu' or np.any(y<=0) or np.any(y>=p.shape[1]) or not np.isfinite(p).all() or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0):
        raise ValueError('invalid CTC posterior or path')
    T=len(p);S=2*len(y)+1
    if T<len(y)+int(np.count_nonzero(y[1:]==y[:-1])):return -np.inf,None
    lab=np.zeros(S,dtype=int);lab[1::2]=y
    skip=np.zeros(S,bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),-np.inf);b=a.copy();a[0,:2]=p[0,lab[:2]]
    for t in range(1,T):
        v=a[t-1]
        a[t]=p[t,lab]+np.logaddexp(np.logaddexp(v,np.r_[-np.inf,v[:-1]]),np.where(skip,np.r_[-np.inf,-np.inf,v[:-2]],-np.inf))
    z=float(np.logaddexp(a[-1,-1],a[-1,-2]));b[-1,-2:]=0.
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,lab]
        b[t]=np.logaddexp(np.logaddexp(v,np.r_[v[1:],-np.inf]),np.r_[np.where(skip[2:],v[2:],-np.inf),-np.inf,-np.inf])
    e=np.full((T,len(y)),-np.inf);e[0,0]=a[0,1]+b[0,1]-z
    for t in range(1,T):
        prev=a[t-1];ix=np.arange(1,S,2)
        incoming=np.logaddexp(prev[ix-1],np.where(skip[ix],prev[np.maximum(ix-2,0)],-np.inf))
        e[t]=incoming+p[t,lab[ix]]+b[t,ix]-z
    w=np.exp(e)
    if not np.allclose(w.sum(0),1,atol=1e-8,rtol=0):raise ValueError('entry probability not conserved')
    return z,w

def contract_entries(logp,paths):
    """Distinct full pronunciation alternatives, uniform prior, unreachable mass zero."""
    if not paths or len(set(map(tuple,paths)))!=len(paths):raise ValueError('missing or duplicate paths')
    z=[];w=[]
    for y in paths:
        a,b=entry_marginals(logp,y);z.append(a);w.append(b)
    norm=float(np.logaddexp.reduce(z))
    if not np.isfinite(norm):return -np.inf,[]
    return norm-np.log(len(paths)),[(tuple(y),float(np.exp(a-norm)),b)for y,a,b in zip(paths,z,w) if b is not None]

def transition_features(x,kind='context',shift=0):
    a=np.asarray(x,dtype=np.float64)
    if a.ndim!=2 or not len(a) or not a.shape[1] or not np.isfinite(a).all() or kind not in ('center','context') or not isinstance(shift,int):raise ValueError('invalid feature request')
    t=np.arange(len(a))+shift
    get=lambda d:a[np.clip(t+d,0,len(a)-1)]
    if kind=='center':left=right=get(0)
    else:left=(get(-2)+get(-1))/2;right=(get(0)+get(1))/2
    return np.c_[left,right,np.ones(len(a))]

def gap_entry_marginals(logp,path,max_gap):
    """Endpoint-constrained CTC, first/last frame emit phone, bounded blank gap.

    Exactly the path topology of GapEndpointBank at one fixed span.
    """
    p=np.asarray(logp,dtype=np.float64);y=np.asarray(path)
    if p.ndim!=2 or not len(p) or y.ndim!=1 or not len(y) or y.dtype.kind not in 'iu' or np.any(y<=0) or np.any(y>=p.shape[1]) or not np.isfinite(p).all() or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0) or not isinstance(max_gap,int) or max_gap<0:
        raise ValueError('invalid endpoint posterior or path')
    T=len(p);G=max_gap;L=len(y)
    if T<L+int(np.count_nonzero(y[1:]==y[:-1])) or (G==0 and np.any(y[1:]==y[:-1])):return -np.inf,None
    S=(L-1)*(G+1)+1;ix=np.arange(0,S,G+1);lab=np.zeros(S,int);lab[ix]=y
    a=np.full((T,S),-np.inf);b=a.copy();a[0,0]=p[0,y[0]]
    def in_edges(prev):
        v=np.full(L,-np.inf)
        v[1:]=np.where(y[1:]!=y[:-1],prev[ix[:-1]],-np.inf)
        if G and L>1:v[1:]=np.logaddexp(v[1:],np.logaddexp.reduce(prev[:-1].reshape(L-1,G+1)[:,1:],axis=1))
        return v
    for t in range(1,T):
        prev=a[t-1];a[t,ix]=p[t,y]+np.logaddexp(prev[ix],in_edges(prev))
        if G and L>1:a[t,:-1].reshape(L-1,G+1)[:,1:]=prev[:-1].reshape(L-1,G+1)[:,:-1]+p[t,0]
    z=float(a[-1,-1])
    if not np.isfinite(z):return -np.inf,None
    b[-1,-1]=0
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,lab]
        b[t,ix]=v[ix]
        if L>1:
            b[t,ix[:-1]]=np.logaddexp(b[t,ix[:-1]],np.where(y[1:]!=y[:-1],v[ix[1:]],-np.inf))
            if G:
                b[t,ix[:-1]]=np.logaddexp(b[t,ix[:-1]],v[ix[:-1]+1])
                dest=b[t,:-1].reshape(L-1,G+1)[:,1:]
                dest[:]=v[ix[1:],None]
                if G>1:dest[:,:-1]=np.logaddexp(dest[:,:-1],v[:-1].reshape(L-1,G+1)[:,2:])
    e=np.full((T,L),-np.inf);e[0,0]=0
    for t in range(1,T):e[t]=in_edges(a[t-1])+p[t,y]+b[t,ix]-z
    w=np.exp(e)
    if not np.allclose(w.sum(0),1,atol=1e-8,rtol=0):raise ValueError('endpoint entry probability not conserved')
    return z,w

def gap_contract_entries(logp,paths,max_gap):
    if not paths or len(set(map(tuple,paths)))!=len(paths):raise ValueError('missing or duplicate paths')
    vals=[gap_entry_marginals(logp,y,max_gap)for y in paths];norm=float(np.logaddexp.reduce([v[0]for v in vals]))
    if not np.isfinite(norm):return -np.inf,[]
    return norm-np.log(len(paths)),[(tuple(y),float(np.exp(a-norm)),b)for y,(a,b) in zip(paths,vals) if b is not None]

def expected_edge_features(features,entries,classes,supported=None):
    """Expected ordered left/right sufficient statistic over full path mixture.

    Factorized labels share the same uncertain entry distribution. Reject any
    *reachable* unsupported pronunciation path; never silently drop it.
    """
    f=np.asarray(features,dtype=float)
    if f.ndim!=2 or not len(f) or not np.isfinite(f).all() or not isinstance(classes,int) or classes<2 or not entries:raise ValueError('invalid edge features')
    known=np.ones(2*classes,bool)if supported is None else np.asarray(supported,bool)
    if known.shape!=(2*classes,):raise ValueError('invalid supported mask')
    Y=np.zeros((len(f),2*classes));mass=0.
    for y,pr,w in entries:
        w=np.asarray(w,float)
        if len(y)<2 or any(not isinstance(k,(int,np.integer))or k<=0 or k>=classes for k in y) or not np.isfinite(pr) or pr<0 or w.shape!=(len(f),len(y)) or not np.isfinite(w).all() or np.any(w<0) or not np.allclose(w.sum(0),1,atol=1e-8,rtol=0):raise ValueError('invalid transition entry')
        if any(not known[a]or not known[classes+b]for a,b in zip(y,y[1:])):raise ValueError('unsupported reachable path')
        for j in range(1,len(y)):
            a,b=y[j-1:j+1];q=.5*pr*w[:,j]/(len(y)-1);Y[:,a]+=q;Y[:,classes+b]+=q
        mass+=pr
    if not np.isclose(mass,1,atol=1e-8,rtol=0):raise ValueError('bad path mixture mass')
    return f.T@Y

def ridge_pair_difference(difference,required,scale=.1):
    """Train-only dual ridge on explicit candidate feature differences."""
    X=np.asarray(difference,dtype=np.float64);t=np.asarray(required,dtype=float)
    if X.ndim!=2 or min(X.shape)<1 or t.shape!=(len(X),) or not np.isfinite(X).all() or not np.isfinite(t).all() or not np.isfinite(scale) or scale<=0:raise ValueError('invalid training inputs')
    G=X@X.T;lam=float(np.median(G.diagonal())*scale)
    if lam<=0:raise ValueError('degenerate feature differences')
    return X.T@np.linalg.solve(G+lam*np.eye(len(G)),t),lam
