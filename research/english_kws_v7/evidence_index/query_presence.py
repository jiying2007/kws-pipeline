"""Query-conditioned posterior features; no keyword identifiers or per-source labels."""
import numpy as np
from scipy.special import expit,logsumexp
from batched_ctc_literal import batch_mass

def head_forward_batch(weights,clips):
    """Torch GRU gate ordering r,z,n; no dependence on padding before lengths."""
    w=weights
    x=np.zeros((len(clips),max(map(len,clips)),clips[0].shape[1]),np.float32)
    for i,a in enumerate(clips):x[i,:len(a)]=a
    x=np.maximum(x@w['proj.weight'].T+w['proj.bias'],0)
    u=x@w['gru.weight_ih_l0'].T+w['gru.bias_ih_l0'];H=w['gru.weight_hh_l0'].shape[1]
    state=np.zeros((len(clips),H),np.float32);states=[]
    for t in range(x.shape[1]):
        v=state@w['gru.weight_hh_l0'].T+w['gru.bias_hh_l0']
        r=expit(u[:,t,:H]+v[:,:H]);z=expit(u[:,t,H:2*H]+v[:,H:2*H])
        n=np.tanh(u[:,t,2*H:]+r*v[:,2*H:]);state=(1-z)*n+z*state
        states.append(state)
    y=np.stack(states,axis=1)@w['out.weight'].T+w['out.bias'];y-=logsumexp(y,axis=-1,keepdims=True)
    return [y[i,:len(a)].copy()for i,a in enumerate(clips)]

def features(logps,prefix,body,alt_body):
    """Ordered full path, prefix, body, same-family foil and per-position support.
    All are literal posterior masses, not calibrated probabilities.
    """
    prefix,body,alt_body=map(tuple,(prefix,body,alt_body));q=prefix+body
    if not prefix or not body or not alt_body:raise ValueError('empty query part')
    paths=[q,prefix,body,prefix+alt_body,alt_body]
    cache={p:np.log(np.maximum(batch_mass(logps,p),1e-24))for p in set(paths+[(k,)for k in set(q)])}
    full,pre,bd,alt,ab=(cache[p]for p in paths)
    tok=np.stack([cache[(k,)]for k in q],axis=1)
    # Negative normalized log mass, conditional compatibility, pairwise margin,
    # constituent coverage, and weakest phone evidence; no reference interval.
    return np.column_stack([full,full/len(q),pre/len(prefix),bd/len(body),
        full-bd,full-pre,full-pre-bd,full-alt,bd-ab,alt/len(prefix+alt_body),
        tok.min(1),tok.mean(1),tok[:,:len(prefix)].min(1),tok[:,len(prefix):].min(1)])

def fit_logistic(x,y,known,reg=.04):
    """Deterministic class-balanced L-BFGS, independent of held data."""
    from scipy.optimize import minimize
    a=np.asarray(x,float)[known];b=np.asarray(y,float)[known]
    if min(b.sum(),len(b)-b.sum())<2:raise ValueError('insufficient labels')
    mu=a.mean(0);sd=np.maximum(a.std(0),.05);a=(a-mu)/sd
    A=np.c_[a,np.ones(len(a))];w=np.where(b>0,.5/b.sum(),.5/(len(b)-b.sum()))
    def obj(v):
        s=A@v;loss=np.sum(w*(np.logaddexp(0,s)-b*s))+.5*reg*np.dot(v[:-1],v[:-1])
        grad=A.T@(w*(expit(s)-b));grad[:-1]+=reg*v[:-1];return loss,grad
    r=minimize(obj,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-12})
    if not r.success:raise RuntimeError(str(r.message))
    return dict(mean=mu,std=sd,weight=r.x,steps=r.nit,loss=r.fun)

def predict(f,x):
    return (x-f['mean'])/f['std']@f['weight'][:-1]+f['weight'][-1]
