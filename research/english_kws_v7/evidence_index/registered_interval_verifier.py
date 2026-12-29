"""Causal acoustic interval verifier. Inputs are candidate-only quantities,
never annotated boundaries. Logistic objective for positive localized intervals."""
import numpy as np
def features(complete,rival,omission,first,last,age,template_ticks):
    x=np.broadcast_arrays(*[np.asarray(v,float)for v in (complete,rival,omission,first,last,age,template_ticks)])
    if not all(np.isfinite(v).all()for v in x)or np.any(x[5]<1)or np.any(x[6]<1):raise ValueError('bad interval features')
    a,b,c,f,l,d,n=x
    return np.stack([a,b,c,c-a,b-a,f,l,d/n,np.log(d/n)],axis=-1)
def binary_loss_gradient(x,y,parameters):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.shape!=(len(x),)or not len(x)or not np.isfinite(x).all()or not np.isfinite(y).all()or np.any((y!=0)&(y!=1)):raise ValueError('bad examples')
    if len(parameters)==2:
        w,b=parameters;z=x@w+b[0];h=None
    elif len(parameters)==4:
        w,b,v,o=parameters;h=np.tanh(x@w+b);z=h@v+o[0]
    else:raise ValueError('bad model')
    loss=np.logaddexp(0,z)-y*z;g=(np.exp(-np.logaddexp(0,-z))-y)/len(y)
    if h is None:grad=[x.T@g,np.array([g.sum()])]
    else:
        q=g[:,None]*v[None,:]*(1-h*h);grad=[x.T@q,q.sum(0),h.T@g,np.array([g.sum()])]
    return float(loss.mean()),grad
def score(x,parameters):
    x=np.asarray(x,float)
    if len(parameters)==2:return x@parameters[0]+parameters[1][0]
    w,b,v,o=parameters;return np.tanh(x@w+b)@v+o[0]
