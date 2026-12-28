"""Differentiable (piecewise) full-path cosine metric for same/different audio.
The chosen minimum cumulative DTW path is treated as fixed for its subgradient;
reported distance is mean along that path, exactly matching full_dtw.
"""
import numpy as np
from enrollment_template_dtw import cosine_cost

def minimum_path(cost):
    c=np.asarray(cost,float)
    if c.ndim!=2 or not c.size or not np.isfinite(c).all() or np.any(c<0):raise ValueError('invalid costs')
    n,m=c.shape;d=np.full((n+1,m+1),np.inf);u=np.full((n+1,m+1),-1,np.int8);d[0,0]=0
    for k in range(2,n+m+1):
        i=np.arange(max(1,k-m),min(n,k-1)+1);j=k-i
        v=np.stack([d[i-1,j-1],d[i-1,j],d[i,j-1]]);r=np.argmin(v,axis=0)
        d[i,j]=d[i-(r!=2),j-(r!=1)]+c[i-1,j-1];u[i,j]=r
    i,j=n,m;p=[]
    while i and j:
        p.append((i-1,j-1));r=u[i,j];i-=int(r!=2);j-=int(r!=1)
    if i or j:raise RuntimeError('unreachable path')
    return np.array(p[::-1],dtype=np.int64)

def _normalized(z):
    norm=np.linalg.norm(z,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm<1e-10):raise ValueError('zero/nonfinite projected frame')
    return z/norm,norm

def aligned_distance_gradient(a,b,W,path=None):
    a=np.asarray(a,float);b=np.asarray(b,float);W=np.asarray(W,float)
    if a.ndim!=2 or b.ndim!=2 or W.ndim!=2 or a.shape[1]!=W.shape[0] or b.shape[1]!=W.shape[0] or not len(a) or not len(b):raise ValueError('bad embeddings')
    x,nx=_normalized(a@W);y,ny=_normalized(b@W)
    c=np.clip(1-x@y.T,0,2);p=minimum_path(c)if path is None else np.asarray(path)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p)or not np.issubdtype(p.dtype,np.integer)or np.any(p<0)or np.any(p[:,0]>=len(x))or np.any(p[:,1]>=len(y)):raise ValueError('bad path')
    i,j=p.T;gx=np.zeros_like(x);gy=np.zeros_like(y)
    sim=np.sum(x[i]*y[j],axis=1,keepdims=True)
    np.add.at(gx,i,-(y[j]-sim*x[i])/nx[i]/len(p));np.add.at(gy,j,-(x[i]-sim*y[j])/ny[j]/len(p))
    return float(c[i,j].mean()),a.T@gx+b.T@gy,p

def distance_cross_entropy(distances,target,temperature=8.):
    d=np.asarray(distances,float)
    if d.ndim!=1 or not len(d)>1 or not np.isfinite(d).all()or not 0<=target<len(d) or temperature<=0:raise ValueError('bad distances')
    z=-temperature*d;u=z-z.max();p=np.exp(u);p/=p.sum()
    loss=-u[target]+np.log(np.exp(u).sum());g=-temperature*p;g[target]+=temperature
    return float(loss),g
