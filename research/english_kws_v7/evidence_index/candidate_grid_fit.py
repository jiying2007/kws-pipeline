"""Matched equal-step balanced logistic fit on a causal candidate feature grid."""
import numpy as np

def standardize(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or len(x)==0 or x.shape[1]!=5 or not np.isfinite(x).all() or not np.all(x[:,3]==1):
        raise ValueError('invalid 5-column grid')
    mean=x.mean(0);scale=np.maximum(x.std(0),1e-3)
    mean[3]=0;scale[3]=1
    return mean,scale

def apply_grid(x,mean,scale,joint):
    x=np.asarray(x,float);mean=np.asarray(mean,float);scale=np.asarray(scale,float)
    if x.ndim!=2 or x.shape[1]!=5 or mean.shape!=(5,) or scale.shape!=(5,) or not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):
        raise ValueError('invalid grid or scale')
    a=np.clip((x-mean)/scale,-8,8)
    if not joint:a[:,4]=0
    return a

def fit_grid(a,y,steps=160,rate=.4):
    a=np.asarray(a,float);y=np.asarray(y)
    if a.ndim!=2 or a.shape[1]!=5 or y.shape!=(len(a),) or not np.isfinite(a).all() or not np.isin(y,[0,1]).all() or not 0<y.sum()<len(y) or steps<1 or not np.isfinite(rate) or rate<=0:
        raise ValueError('invalid fit')
    weight=np.where(y,.5/y.sum(),.5/(len(y)-y.sum()))
    w=np.zeros(5)
    for _ in range(steps):
        p=np.exp(-np.logaddexp(0,-a@w))
        w-=rate*(a.T@(weight*(p-y)))
    return w

def rising_events(score):
    a=np.asarray(score,float)
    if a.ndim!=1 or not np.isfinite(a).all():raise ValueError('invalid scores')
    on=a>0
    return np.flatnonzero(on & ~np.r_[False,on[:-1]]) if len(on) else np.empty(0,int)
