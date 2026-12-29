"""Same-window normalized trajectory and dev-calibrated diagnostic distance."""
import numpy as np

def trajectory(x,t,lo,hi,bins):
    x=np.asarray(x,float);t=np.asarray(t,float)
    if x.ndim!=2 or len(x)!=len(t)or not np.isfinite(x).all()or not np.isfinite(t).all()or len(t)<1 or np.any(np.diff(t)<=0)or lo>=hi or bins<2:raise ValueError('bad features')
    mask=(t>=lo)&(t<=hi)
    if not mask.any():return None
    y=x[mask];tt=t[mask]
    tt=(tt-lo)/(hi-lo);z=np.linspace(0,1,bins)
    return np.stack([np.interp(z,tt,y[:,k])for k in range(x.shape[1])],1)

def batch_dtw(x,y,band=4):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.shape!=y.shape or x.ndim!=3 or not np.isfinite(x).all()or not np.isfinite(y).all()or band<0:raise ValueError('bad DTW batch')
    x=x/np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1e-12);y=y/np.maximum(np.linalg.norm(y,axis=2,keepdims=True),1e-12)
    c=1-np.clip(x@y.transpose(0,2,1),-1,1);B,N,_=c.shape;d=np.full((B,N+1,N+1),np.inf);d[:,0,0]=0.
    for i in range(1,N+1):
        for j in range(max(1,i-band),min(N,i+band)+1):
            d[:,i,j]=c[:,i-1,j-1]+np.minimum(np.minimum(d[:,i-1,j],d[:,i,j-1]),d[:,i-1,j-1])
    return d[:,N,N]/N

def negative_cutoff(dist,alpha=.05):
    a=np.asarray(dist,float)
    if a.ndim!=1 or not len(a)or np.isnan(a).any()or np.isneginf(a).any()or not 0<=alpha<1:raise ValueError('bad calibration')
    k=min(len(a)-1,int(np.floor(alpha*len(a))));v=float(np.sort(a)[k])
    # Strict less-than cutoff; if missing controls make cutoff infinite,
    # do not turn absent evidence into permissive acceptance.
    return v if np.isfinite(v)else -np.inf

def ridge3(x,y,lam=.1):
    x=np.asarray(x,float);y=np.asarray(y,int)
    if x.ndim!=2 or len(x)!=len(y)or set(y)!={0,1,2}or not np.isfinite(x).all()or lam<=0:raise ValueError('insufficient finite three-role train')
    mu=x.mean(0);sd=np.maximum(x.std(0),.001);a=(x-mu)/sd;a=np.c_[a,np.ones(len(a))]/np.sqrt(a.shape[1]+1);Y=np.eye(3)[y]
    w=a.T@np.linalg.solve(a@a.T+lam*np.eye(len(a)),Y)
    return mu,sd,w

def ridge_predict(x,fit):
    mu,sd,w=fit;a=(np.asarray(x,float)-mu)/sd;a=np.c_[a,np.ones(len(a))]/np.sqrt(a.shape[1]+1)
    return a@w
