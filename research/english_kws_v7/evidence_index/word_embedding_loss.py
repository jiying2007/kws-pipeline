"""Complete-interval cross-root identity and prototype supervision."""
import numpy as np

def normalize(z):
    z=np.asarray(z,float)
    n=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-8)
    return z/n,n

def normalize_backward(e,n,g):
    return (g-e*np.sum(e*g,axis=1,keepdims=True))/n

def crossroot_loss(e,temp=.2):
    e=np.asarray(e,float)
    if e.ndim!=2 or len(e)<4 or len(e)%2 or not np.isfinite(e).all()or temp<=0:raise ValueError('bad matched embedding batch')
    n=len(e)//2;a=e[:n];b=e[n:];v=a@b.T/temp
    def sm(x):
        s=x-x.max(1,keepdims=True);p=np.exp(s);p/=p.sum(1,keepdims=True);return p,-np.log(np.maximum(np.diag(p),1e-300)).mean()
    p,l=sm(v);q,k=sm(v.T);d=(p+q.T-2*np.eye(n))/(2*n)
    return (l+k)/2,np.concatenate((d@b/temp,d.T@a/temp))
def teacher_loss(e,y):
    e,y=np.asarray(e,float),np.asarray(y,float)
    if e.shape!=y.shape or e.ndim!=2 or not np.isfinite(e).all()or not np.isfinite(y).all():raise ValueError('teacher shape')
    return float(np.mean(1-np.sum(e*y,axis=1))),-y/len(e)
