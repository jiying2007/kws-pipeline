"""Small shared query-role verifier trained on actual candidate receipts."""
import numpy as np
def unit(x):
    x=np.asarray(x,float);return x/max(float(np.linalg.norm(x)),1e-8)
def pair_features(geometry,e,q):
    geometry=np.asarray(geometry,float);e=unit(e);q=unit(q)
    if geometry.shape!=(9,)or e.shape!=(32,)or q.shape!=(32,)or not np.isfinite(geometry).all()or not np.isfinite(e).all()or not np.isfinite(q).all():raise ValueError('invalid pair')
    return np.r_[geometry,np.abs(e-q),e*q]
def forward(p,X):
    W,b,v,c=p;h=np.tanh(X@W+b);return h@v+c[0],h
def loss_grad(p,X,y,target,arm):
    z,h=forward(p,X);y=np.asarray(y);target=np.asarray(target,float);known=y>=0
    if not np.isfinite(z).all() or not np.isfinite(target).all() or not np.isin(y,[-1,0,1]).all():raise ValueError('invalid scores')
    loss=0.;g=np.zeros_like(z)
    if arm in ('identity','joint'):
        for label in (0,1):
            a=y==label
            if a.any():
                loss+=.5*np.mean(np.logaddexp(0,z[a])-label*z[a]);g[a]+=.5*(np.exp(-np.logaddexp(0,-z[a]))-label)/a.sum()
    if arm in ('teacher','joint'):
        k=.5 if arm=='joint'else 1.;d=z-target;u=np.abs(d);loss+=k*np.mean(np.where(u<1,.5*d*d,u-.5));g+=k*np.clip(d,-1,1)/len(d)
    if arm not in ('identity','joint','teacher'):raise ValueError('unknown arm')
    W,b,v,c=p;dh=g[:,None]*v[None,:]*(1-h*h)
    return float(loss),[X.T@dh,dh.sum(0),h.T@g,np.array([g.sum()])]
