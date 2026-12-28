"""Centered ridge regression with output-optimal low-rank factorization."""
import numpy as np
def reduced_rank(X,Y,rank,ridge=1e-3):
    x,y=np.asarray(X,dtype=np.float64),np.asarray(Y,dtype=np.float64)
    if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y)or len(x)<2 or not 0<rank<=min(x.shape[1],y.shape[1])or ridge<=0 or not np.isfinite(x).all()or not np.isfinite(y).all():raise ValueError("invalid regression")
    xm=x.mean(0);ym=y.mean(0);a=x-xm;b=y-ym
    # Solve ridge normal equations. Optimal constrained model in the ridge metric:
    # top eigenspace of Y^T X (X^T X + lambda I)^-1 X^T Y.
    g=a.T@a/len(a);c=a.T@b/len(a);lam=ridge*max(np.trace(g)/len(g),1e-12)
    w=np.linalg.solve(g+lam*np.eye(len(g)),c);q=(c.T@w+w.T@c)/2
    _,U=np.linalg.eigh(q);u=U[:,-rank:];A=w@u;B=u.T;bias=ym-xm@A@B
    return A.astype(np.float32),B.astype(np.float32),bias.astype(np.float32)
