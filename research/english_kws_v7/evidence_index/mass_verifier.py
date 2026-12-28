"""Train-only standardized, balanced L2 binary logistic verifier.
A query-independent model uses acoustic mass features. No target-specific fit.
"""
import numpy as np
def fit_mass_verifier(x,positive,l2=.1):
    x=np.asarray(x,float);y=np.asarray(positive)
    if x.ndim!=2 or not x.shape[1] or y.ndim!=1 or len(x)!=len(y) or y.dtype.kind!='b' or not y.any() or y.all() or not np.isfinite(x).all() or not np.isfinite(l2) or l2<=0:raise ValueError('invalid fit data')
    y=y.astype(float);n_pos=int(y.sum());w=np.where(y,1/(2*n_pos),1/(2*(len(y)-n_pos)))
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-3);z=np.c_[(x-mu)/sd,np.ones(len(x))];b=np.zeros(z.shape[1]);l=np.r_[np.full(z.shape[1]-1,l2),0.]
    loss=lambda b:float(np.sum(w*(np.logaddexp(0,z@b)-y*(z@b)))+.5*(l*b*b).sum())
    losses=[loss(b)]
    for i in range(24):
        p=1/(1+np.exp(-np.clip(z@b,-60,60)));grad=z.T@(w*(p-y))+l*b;H=(z.T*(w*p*(1-p)))@z+np.diag(l+1e-9);step=np.linalg.solve(H,grad);lr=1.
        while lr>1e-6 and loss(b-lr*step)>losses[-1]+1e-12:lr*=.5
        b-=lr*step;losses.append(loss(b))
        if np.linalg.norm(grad)<1e-8:break
    return mu,sd,b,losses
def predict_mass_verifier(x,mu,sd,b):
    x=np.asarray(x,float);mu=np.asarray(mu,float);sd=np.asarray(sd,float);b=np.asarray(b,float)
    if x.ndim!=2 or mu.shape!=(x.shape[1],) or sd.shape!=mu.shape or b.shape!=(x.shape[1]+1,)or np.any(sd<=0)or not all(np.isfinite(v).all()for v in (x,mu,sd,b)):raise ValueError('invalid verifier')
    z=np.c_[(x-mu)/sd,np.ones(len(x))]@b
    return 1/(1+np.exp(-np.clip(z,-60,60)))
