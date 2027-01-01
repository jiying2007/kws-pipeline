"""Frozen posterior falsification: distinct increasing slots and exact CTC substring/not-substring mass."""
import numpy as np

def ordered(x):
    """Maximum additive path with strictly increasing frame indices; same-slot reuse forbidden."""
    x=np.asarray(x,float);m,n=x.shape
    if not m or n<m or not np.isfinite(x).all():raise ValueError("invalid evidence matrix")
    d=x[0].copy();backs=[]
    for j in range(1,m):
        k=np.maximum.accumulate(d);idx=np.maximum.accumulate(np.where(d==k,np.arange(n),-1))
        q=np.r_[-np.inf,k[:-1]]+x[j];backs.append(np.r_[-1,idx[:-1]]);d=q
    t=int(d.argmax());p=[t]
    for b in backs[::-1]:t=int(b[t]);p.append(t)
    p=np.array(p[::-1]);sel=x[np.arange(m),p]
    if not (np.diff(p)>0).all():raise ValueError("nonmonotone path")
    return float(sel.mean()),float(sel.min()),p.tolist()

def position_odds(logp,ids):
    p=np.exp(np.asarray(logp,dtype=np.float64))
    return np.log(np.maximum(p[:,ids].T,1e-30))-np.log(np.maximum(1-p[:,ids].T,1e-30))

def transitions(query,C,ignored):
    m=len(query);out=np.zeros((m,C),np.int64)
    for j in range(m):
        for c in range(C):
            if c in ignored:out[j,c]=j;continue
            seq=tuple(query[:j])+(c,)
            out[j,c]=max(k for k in range(min(m,len(seq))+1)if tuple(query[:k])==seq[len(seq)-k:])
    return out

def substring_mass(prob,query,blank,ignored=()):
    """CTC collapse consecutive raw identical symbols, then remove ignored closures.
    The accepting event is occurrence of canonical query anywhere (NOT whole-word boundary).
    Partition all possible raw paths into occurrence/non-occurrence on the same span.
    """
    p=np.asarray(prob,np.float64);T,C=p.shape;m=len(query)
    if not m or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1,atol=1e-6):raise ValueError("invalid distribution")
    if blank in query or any(q in ignored for q in query):raise ValueError("invalid query")
    tr=transitions(query,C,set(ignored));ind=tr*np.int64(C)+np.arange(C)[None,:]
    v=np.zeros((m,C));v[0,blank]=1;hit=0.
    for row in p:
        totals=v.sum(1,keepdims=True);fresh=np.maximum(0.,totals-v)*row
        fresh[:,blank]=0.;rep=v*row;rep[:,blank]=v.sum(1)*row[blank]
        z=np.bincount(ind.ravel(),fresh.ravel(),minlength=(m+1)*C).reshape(m+1,C)
        hit=hit*row.sum()+z[m].sum();v=z[:m]+rep
    miss=v.sum()
    if abs(hit+miss-1)>1e-5:raise ValueError("partition")
    return float(hit),float(miss)
