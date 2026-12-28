"""Exact CTC raw-path collapse followed by token deletion/projection.
Unlike merging raw emission classes first, ignored labels still break raw repeats.
"""
import numpy as np

def projected_exact_mass(logp,query,mapping):
    x=np.asarray(logp,dtype=np.float64);q=tuple(query);mapping=tuple(map(tuple,mapping))
    if x.ndim!=2 or len(x)==0 or x.shape[1]!=len(mapping) or not np.isfinite(x).all()or len(mapping)<2 or mapping[0] or any(v<=0 for a in mapping for v in a)or any(v<=0 for v in q):raise ValueError('invalid projected CTC')
    p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True);L=len(q);C=len(mapping);d=np.zeros((L+1,C));d[0,0]=1.;dest=[]
    for k in range(1,C):
        a=mapping[k];dest.append([(i,i+len(a))for i in range(L-len(a)+1)if q[i:i+len(a)]==a])
    for row in p:
        total=d.sum(1);nd=np.zeros_like(d);nd[:,0]=total*row[0];nd[:,1:]=d[:,1:]*row[1:];delta=np.maximum(total[:,None]-d[:,1:],0.)*row[None,1:]
        for k,ids in enumerate(dest):
            for i,j in ids:nd[j,k+1]+=delta[i,k]
        d=nd
    return float(d[L].sum())

def projected_partition(logp,paths,mapping):
    paths=tuple(map(tuple,paths))
    if not paths or len(set(paths))!=len(paths):raise ValueError('distinct canonical paths required')
    a=np.array([projected_exact_mass(logp,q,mapping)for q in paths]);s=a.sum()
    if s>1+1e-10:raise ValueError('mass violation')
    return np.r_[a,max(0.,1-s)]

def project_counts(counts,mapping,classes):
    x=np.asarray(counts,float)
    if x.ndim!=1 or len(x)!=len(mapping) or not np.isfinite(x).all()or np.any(x<0):raise ValueError('invalid counts')
    a=np.zeros(classes)
    for k,m in enumerate(mapping):
        for v in m:
            if not 0<v<classes:raise ValueError('invalid target')
            a[v]+=x[k]
    return a

def projected_occurrence(logp,query,mapping):
    """Literal occurrence after raw CTC collapse then declared projection."""
    x=np.asarray(logp,dtype=np.float64);q=tuple(query);mapping=tuple(map(tuple,mapping))
    if x.ndim!=2 or not len(x)or x.shape[1]!=len(mapping)or not np.isfinite(x).all()or mapping[0]or not q or any(v<=0 for v in q)or any(v<=0 for a in mapping for v in a):raise ValueError('invalid projected occurrence')
    C=len(mapping);L=len(q);p=np.exp(x-x.max(1,keepdims=True));p/=p.sum(1,keepdims=True);dest=np.empty((L,C-1),dtype=int)
    for i in range(L):
        for k in range(1,C):
            a=q[:i]+mapping[k]
            found=any(a[j:j+L]==q for j in range(len(a)-L+1))
            dest[i,k-1]=L if found else max(j for j in range(min(L-1,len(a))+1)if j==0 or a[-j:]==q[:j])
    d=np.zeros((L,C));d[0,0]=1.;accepted=0.;col=np.broadcast_to(np.arange(1,C)[None,:],dest.shape)
    for row in p:
        total=d.sum(1);n=np.zeros((L+1,C));n[:L,0]=total*row[0];n[:L,1:]=d[:,1:]*row[1:];delta=np.maximum(total[:,None]-d[:,1:],0.)*row[None,1:];np.add.at(n,(dest.ravel(),col.ravel()),delta.ravel());accepted+=n[L].sum();d=n[:L]
    if abs(accepted+d.sum()-1)>1e-9:raise ValueError('mass violation')
    return float(np.clip(accepted,0,1))
