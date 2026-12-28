"""Open query logistic loss on the exact monotonic CTC best path.
Each query position contributes equally, plus the weakest-position margin.
Uses a piecewise gradient on the selected path/peaks, not a soft alignment.
"""
import numpy as np

def position_margin_loss(logp,query,positive):
    x=np.asarray(logp,float);q=np.asarray(query,int)
    if x.ndim!=2 or x.shape[1]<3 or len(q)==0 or np.any(q<=0) or np.any(q>=x.shape[1]) or not np.isfinite(x).all():raise ValueError("bad query")
    T,C=x.shape;n=len(q)
    if T<n+np.count_nonzero(q[1:]==q[:-1]):return None
    z=np.zeros(2*n+1,int);z[1::2]=q;S=len(z)
    prev=np.full(S,-np.inf);prev[0]=0.;back=np.zeros((T,S),np.int8)
    allow=(z!=0)&(np.arange(S)>=2)&(z!=np.roll(z,2))
    for i in range(T):
        a=np.stack([prev,np.r_[-np.inf,prev[:-1]],np.where(allow,np.r_[-np.inf,-np.inf,prev[:-2]],-np.inf)])
        back[i]=np.argmax(a,axis=0);prev=a.max(0)+x[i,z]
    j=S-1 if prev[-1]>prev[-2]else S-2;st=np.empty(T,int)
    if not np.isfinite(prev[j]):return None
    for i in range(T-1,-1,-1):st[i]=j;j-=int(back[i,j])
    pos=[];marg=[]
    for k,c in enumerate(q):
        ii=np.flatnonzero(st==2*k+1);i=ii[np.argmax(x[ii,c])]
        a=x[i,1:].copy();a[c-1]=-np.inf;other=1+int(np.argmax(a))
        pos.append((i,c,other));marg.append(x[i,c]-x[i,other])
    v=np.array(marg);weak=int(np.argmin(v));s=.5*v.mean()+.5*v[weak]
    y=1. if positive else -1.;loss=np.logaddexp(0,-y*s);ds=-y/(1+np.exp(np.clip(y*s,-60,60)))
    g=np.zeros_like(x)
    for k,(i,c,other) in enumerate(pos):
        a=ds*(.5/n+.5*(k==weak));g[i,c]+=a;g[i,other]-=a
    # Margin derivatives sum to zero per frame, so also valid wrt logits.
    return float(loss),g,float(s)
