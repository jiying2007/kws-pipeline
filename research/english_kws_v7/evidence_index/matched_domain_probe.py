"""Matched conditional physical-feature probe, not a wake classifier."""
import numpy as np

def fit_matched(X,y,group,view,context,mode):
    X=np.asarray(X,float);y=np.asarray(y,float);n=len(X)
    if X.ndim!=2 or y.shape!=(n,)or set(y)!=set([-1,1])or not np.isfinite(X).all()or any(len(z)!=n for z in (group,view,context))or mode not in ('base','contrast','invariant','joint'):
        raise ValueError('bad matched data')
    lookup={(group[i],view[i],context[i],int(y[i])):i for i in range(n)}
    if len(lookup)!=n:raise ValueError('duplicate view/context role')
    mu=X.mean(0);sd=np.maximum(X.std(0),1e-4);A=np.c_[(X-mu)/sd,np.ones(n)]
    M=A.T@A;rhs=A.T@y;reg=np.eye(A.shape[1])*2.;reg[-1,-1]=1e-8;M+=reg
    pairs=[];cons=[]
    for i in range(n):
        g,v,c,t=group[i],view[i],context[i],int(y[i])
        if t==1:
            j=lookup.get((g,v,c,-1))
            if j is None:raise ValueError('missing paired role')
            pairs.append(A[i]-A[j])
        for j in range(i+1,n):
            if group[j]==g and y[j]==t and (view[j]!=v or context[j]!=c):
                cons.append(A[i]-A[j])
    if len(pairs)*2!=n or not cons:raise ValueError('incomplete matched cohort')
    if mode in ('contrast','joint'):
        Q=np.stack(pairs);w=.5*n/len(Q);M+=w*(Q.T@Q);rhs+=w*(Q.T@np.full(len(Q),2.))
    if mode in ('invariant','joint'):
        Q=np.stack(cons);w=.5*n/len(Q);M+=w*(Q.T@Q)
    return mu,sd,np.linalg.solve(M,rhs),len(pairs),len(cons)
