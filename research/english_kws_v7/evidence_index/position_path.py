"""CTC max-path plus equal-position evidence for an explicit phone query.
The input is a finite already available interval. NO_PATH != a numeric score.
No posterior values outside the interval are consulted; no enrolment is needed.
"""
import numpy as np

def position_features(logp, query):
    x=np.asarray(logp,dtype=float); q=np.asarray(query,dtype=int)
    if x.ndim!=2 or x.shape[1]<3 or not len(q) or np.any(q<=0) or np.any(q>=x.shape[1]) or not np.isfinite(x).all():
        raise ValueError("invalid interval/query")
    t=len(x); n=len(q)
    if t<n+np.count_nonzero(q[1:]==q[:-1]):return None
    z=np.zeros(2*n+1,int); z[1::2]=q
    s=len(z); prev=np.full(s,-np.inf); prev[0]=0.
    back=np.zeros((t,s),np.int16)
    allow=(z!=0)&(np.arange(s)>=2)&(z!=np.roll(z,2))
    for i in range(t):
        a=np.stack([prev,np.r_[-np.inf,prev[:-1]],np.where(allow,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf)])
        k=np.argmax(a,axis=0); back[i]=k
        prev=np.max(a,axis=0)+x[i,z]
    j=s-1 if prev[-1]>prev[-2] else s-2
    value=prev[j]
    if not np.isfinite(value):return None
    states=np.empty(t,int)
    for i in range(t-1,-1,-1):
        states[i]=j;j-=int(back[i,j])
    peaks=[];margins=[]
    for k,c in enumerate(q):
        r=x[states==2*k+1]
        if not len(r):raise RuntimeError("missing mandatory state")
        ix=np.argmax(r[:,c]); peaks.append(r[ix,c])
        # Compete against all other real phone classes, not silence.
        other=np.delete(r[ix,1:],c-1)
        margins.append(r[ix,c]-np.max(other))
    a=np.array(peaks); b=np.array(margins)
    return np.array([value/t,a.mean(),a.min(),b.mean(),b.min(),np.mean(b>0),np.mean(a>=np.log(.30)),np.log(t/n)],float)

def batch_position_features(logp, query):
    """Equal-length B x T x C windows; scalar-compatible, bounded batch."""
    x=np.asarray(logp,float);q=np.asarray(query,int)
    if x.ndim!=3 or x.shape[2]<3 or not len(q) or np.any(q<=0) or np.any(q>=x.shape[2]) or not np.isfinite(x).all():raise ValueError("invalid windows/query")
    B,T,C=x.shape;n=len(q);S=2*n+1
    if T<n+np.count_nonzero(q[1:]==q[:-1]):return None
    z=np.zeros(S,int);z[1::2]=q; prev=np.full((B,S),-np.inf);prev[:,0]=0
    allow=(z!=0)&(np.arange(S)>=2)&(z!=np.roll(z,2)); back=np.zeros((B,T,S),np.int8)
    for i in range(T):
        a=np.stack([prev,np.pad(prev[:,:-1],((0,0),(1,0)),constant_values=-np.inf),
                    np.where(allow,np.pad(prev[:,:-2],((0,0),(2,0)),constant_values=-np.inf),-np.inf)])
        back[:,i]=np.argmax(a,axis=0);prev=np.max(a,axis=0)+x[:,i,z]
    j=np.where(prev[:,-1]>prev[:,-2],S-1,S-2);ix=np.arange(B);v=prev[ix,j];st=np.empty((B,T),int)
    for i in range(T-1,-1,-1):st[:,i]=j;j-=back[ix,i,j]
    peaks=[];margins=[]
    for k,c in enumerate(q):
        i=np.argmax(np.where(st==2*k+1,x[:,:,c],-np.inf),axis=1)
        p=x[ix,i,c];a=x[ix,i,1:].copy();a[:,c-1]=-np.inf
        peaks.append(p);margins.append(p-a.max(1))
    a=np.stack(peaks,1);b=np.stack(margins,1)
    return np.stack([v/T,a.mean(1),a.min(1),b.mean(1),b.min(1),np.mean(b>0,1),np.mean(a>=np.log(.30),1),np.full(B,np.log(T/n))],1)

def position_trace(logp,query):
    """Return chosen frame, phone log probability and competing real-phone margin per position."""
    x=np.asarray(logp,float);q=np.asarray(query,int)
    if x.ndim!=2 or x.shape[1]<3 or not len(q) or np.any(q<=0) or np.any(q>=x.shape[1]) or not np.isfinite(x).all():raise ValueError("invalid interval/query")
    T=len(x);n=len(q);S=2*n+1
    if T<n+np.count_nonzero(q[1:]==q[:-1]):return None
    z=np.zeros(S,int);z[1::2]=q;v=np.full(S,-np.inf);v[0]=0.;bk=np.zeros((T,S),np.int8)
    allow=(z!=0)&(np.arange(S)>=2)&(z!=np.roll(z,2))
    for t in range(T):
        a=np.stack([v,np.r_[-np.inf,v[:-1]],np.where(allow,np.r_[-np.inf,-np.inf,v[:-2]],-np.inf)])
        bk[t]=np.argmax(a,axis=0);v=a.max(0)+x[t,z]
    j=S-1 if v[-1]>v[-2]else S-2;st=np.empty(T,int)
    if not np.isfinite(v[j]):return None
    for t in range(T-1,-1,-1):st[t]=j;j-=int(bk[t,j])
    out=[]
    for k,c in enumerate(q):
        a=np.flatnonzero(st==2*k+1);t=int(a[np.argmax(x[a,c])]);other=x[t,1:].copy();other[c-1]=-np.inf
        out.append((t,float(x[t,c]),float(x[t,c]-other.max())))
    return out
