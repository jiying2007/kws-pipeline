"""Exact fixed-span CTC objective constrained to emit first and last query
phones at the two endpoints. Gradient of negative log mass w.r.t. logits.
No leading or trailing blank; internal repeats and blank transitions exact."""
import numpy as np

def endpoint_loss_gradient(logp,target):
    p=np.asarray(logp,dtype=float);y=np.asarray(target,dtype=int)
    if p.ndim!=2 or y.ndim!=1 or not len(y)or np.any(y<=0)or np.any(y>=p.shape[1])or not np.isfinite(p).all():raise ValueError('invalid endpoint paths')
    T,C=p.shape
    if T<len(y)+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable endpoint path')
    lab=np.zeros(2*len(y)-1,dtype=int);lab[::2]=y;S=len(lab)
    skip=np.zeros(S,bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),-np.inf);a[0,0]=p[0,lab[0]]
    for t in range(1,T):
        v=a[t-1];one=np.full(S,-np.inf);one[1:]=v[:-1]
        two=np.full(S,-np.inf);two[2:]=v[:-2] if S>2 else []
        a[t]=p[t,lab]+np.logaddexp(np.logaddexp(v,one),np.where(skip,two,-np.inf))
    mass=a[-1,-1];b=np.full((T,S),-np.inf);b[-1,-1]=0
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,lab];one=np.full(S,-np.inf);one[:-1]=v[1:];two=np.full(S,-np.inf)
        if S>2:two[:-2]=np.where(skip[2:],v[2:],-np.inf)
        b[t]=np.logaddexp(np.logaddexp(v,one),two)
    occ=np.exp(a+b-mass);g=np.exp(p)
    if not np.allclose(occ.sum(1),1,atol=1e-7,rtol=0):raise ValueError('invalid endpoint occupancy')
    for j,k in enumerate(lab):g[:,k]-=occ[:,j]
    return -float(mass)/len(y),g/len(y)
