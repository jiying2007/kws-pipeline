"""Exact gradient for bounded anchored CTC and matched joint-foil contrast.
All paths on an identical frozen interval, no target acceptance policy.
"""
import numpy as np

def anchored_loss_gradient(logp,path,gap=8):
    p=np.asarray(logp,float);y=np.asarray(path,dtype=int)
    if p.ndim!=2 or not len(p) or not np.isfinite(p).all() or y.ndim!=1 or not len(y) or np.any((y<1)|(y>=p.shape[1])) or not isinstance(gap,int) or gap<1 or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-5,rtol=0):raise ValueError('invalid anchored gradient')
    if len(p)<len(y)+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable path')
    L=len(y);phones=np.arange(L)*(gap+1);S=int(phones[-1])+1
    lab=np.zeros(S,int);lab[phones]=y
    pred=[[] for _ in range(S)]
    for j,k in enumerate(phones):
        pred[k].append(k)
        if j:
            a=int(phones[j-1]);pred[k].extend(range(a+1,k))
            if y[j]!=y[j-1]:pred[k].append(a)
        if j+1<L:
            for b in range(k+1,k+gap+1):pred[b]=[b-1]
    succ=[[] for _ in range(S)]
    for j,v in enumerate(pred):
        for i in v:succ[i].append(j)
    def index(z):
        m=max(map(len,z));a=np.full((len(z),m),S,dtype=int)
        for i,v in enumerate(z):a[i,:len(v)]=v
        return a
    pi,si=index(pred),index(succ);T=len(p)
    a=np.full((T,S),-np.inf);a[0,0]=p[0,lab[0]]
    for t in range(1,T):a[t]=p[t,lab]+np.logaddexp.reduce(np.r_[a[t-1],-np.inf][pi],axis=1)
    mass=a[-1,-1]
    if not np.isfinite(mass):raise ValueError('unreachable anchored path')
    b=np.full((T,S),-np.inf);b[-1,-1]=0.
    for t in range(T-2,-1,-1):
        b[t]=np.logaddexp.reduce(np.r_[b[t+1]+p[t+1,lab],-np.inf][si],axis=1)
    q=np.exp(a+b-mass);d=np.exp(p).copy()
    for j,k in enumerate(lab):d[:,k]-=q[:,j]
    return -float(mass),d

def joint_foil_margin(logp,positive,negatives,gap=8,margin=.5):
    """Same number and length of foils, independently normalized complete-path mass.
    A double-edit foil is a hypothetical reference, not an observed utterance.
    """
    if not negatives or len(set(map(tuple,negatives)))!=len(negatives) or any(len(y)!=len(positive) or tuple(y)==tuple(positive) for y in negatives) or not np.isfinite(margin) or margin<0:raise ValueError('invalid matched joint foils')
    a,da=anchored_loss_gradient(logp,positive,gap);loss=0.;d=np.zeros_like(da);L=len(positive)
    for y in negatives:
        b,db=anchored_loss_gradient(logp,y,gap);z=margin+(a-b)/L
        loss+=float(np.logaddexp(0,z))/len(negatives)
        w=float(np.exp(-np.logaddexp(0.,-z)))/(len(negatives)*L)
        d+=w*(da-db)
    return loss,d
