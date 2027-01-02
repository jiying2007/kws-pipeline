"""Exact CTC transcript and occurrence mass. Fixed windows; no trained parameters."""
import numpy as np

def mass(p,q,blank=39):
    """p [batch, frames, symbols], normalized. q nonblank, nonempty.
    Return exact, contains, blank masses. All nonquery nonblank symbols
    can be lumped: any emission resets KMP to zero and cannot advance it.
    """
    p=np.asarray(p,dtype=np.float64);q=tuple(q);assert p.ndim==3 and q and blank not in q
    symbols=sorted(set(q));k=len(q);n,t,v=p.shape
    a=p[:,:,symbols];other=np.delete(p,symbols+[blank],axis=2).sum(2)
    probs=np.concatenate([a,p[:,:,blank:blank+1],other[:,:,None]],2)
    m=len(symbols);b=m;o=m+1;look={s:i for i,s in enumerate(symbols)};q=tuple(look[s]for s in q)
    trans=np.zeros((k,m+2),int)
    for j in range(k):
        for c in range(m):
            seq=q[:j]+(c,)
            trans[j,c]=max(l for l in range(min(k,len(seq))+1) if not l or seq[-l:]==q[:l])
    occ=np.zeros((n,k,m+2));occ[:,0,b]=1.;success=np.zeros(n)
    ext=np.array([b]+[x for c in q for x in (c,b)])
    exact=np.zeros((n,2*k+1));exact[:,0]=1
    skip=np.zeros(2*k+1,bool);skip[2:]=(ext[2:]!=b)&(ext[2:]!=ext[:-2])
    for i in range(t):
        r=probs[:,i];tot=occ.sum(2); nxt=np.zeros_like(occ)
        nxt[:,:,b]=tot*r[:,b,None]
        # repeated raw nonblank -> no emission
        for c in range(m+2):
            if c==b:continue
            nxt[:,:,c]+=occ[:,:,c]*r[:,c,None]
            emit=(tot-occ[:,:,c]).clip(min=0)*r[:,c,None]
            for j in range(k):
                dest=trans[j,c]
                if dest==k:success+=emit[:,j]
                else:nxt[:,dest,c]+=emit[:,j]
        occ=nxt
        z=exact.copy();z[:,1:]+=exact[:,:-1];z[:,2:]+=exact[:,:-2]*skip[2:]
        exact=z*r[:,ext]
    assert np.max(np.abs(occ.sum((1,2))+success-1))<1e-5
    return np.stack([exact[:,-2:].sum(1),success,np.prod(p[:,:,blank],1)],1)

def released(n,k):
    """V1373 choose(..., None, 0): rotate duration at each 5-frame end."""
    lengths=[k*j for j in (4,6,8,10)]
    return np.asarray([(e-l,l) for e in range(0,n+1,5) if (a:=[d for d in lengths if d<=e]) for l in [a[(e//5)%len(a)]]],int).reshape(-1,2)

def score_windows(p,q,windows):
    out=np.empty((len(windows),3))
    for d in np.unique(windows[:,1]):
        ix=np.flatnonzero(windows[:,1]==d)
        z=p[windows[ix,0,None]+np.arange(d)]
        out[ix]=mass(z,q)
    return out
