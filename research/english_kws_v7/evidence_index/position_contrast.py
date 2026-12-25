"""Research-only CTC reference position pooling and cross-source contrast.
Text-conditioned teacher timing is a weak hypothesis, not acoustic truth.
"""
import numpy as np

def position_weights(logp,path):
    p=np.asarray(logp,dtype=np.float64);y=np.asarray(path,dtype=np.int64)
    if p.ndim!=2 or y.ndim!=1 or not len(y) or np.any(y<=0) or np.any(y>=p.shape[1]) or not np.isfinite(p).all():
        raise ValueError('bad CTC path')
    T=len(p)
    if T<len(y)+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable path')
    lab=np.zeros(2*len(y)+1,dtype=int);lab[1::2]=y;neg=-np.inf;S=len(lab)
    skip=np.zeros(S,dtype=bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),neg);a[0,:2]=p[0,lab[:2]]
    for t in range(1,T):
        v=a[t-1];a[t]=p[t,lab]+np.logaddexp(np.logaddexp(v,np.r_[neg,v[:-1]]),np.where(skip,np.r_[neg,neg,v[:-2]],neg))
    b=np.full((T,S),neg);b[-1,-2:]=0
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,lab]
        b[t]=np.logaddexp(np.logaddexp(v,np.r_[v[1:],neg]),np.r_[np.where(skip[2:],v[2:],neg),neg,neg])
    z=a[:,1::2]+b[:,1::2]
    norm=np.logaddexp.reduce(z,axis=0)
    if not np.isfinite(norm).all():raise ValueError('state never reachable')
    w=np.exp(z-norm)
    if not np.allclose(w.sum(0),1,atol=1e-9):raise ValueError('bad occupancy')
    return w

def contrast(a,b,labels,positive,eligible=None,temperature=.2):
    """One-direction same-phone contrast vs different-phone negatives.
    Same-label nonselected keys are excluded, not treated as false negatives.
    Returns loss, gradients wrt unnormalized position embeddings.
    """
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64);y=np.asarray(labels);pos=np.asarray(positive,dtype=int)
    if a.ndim!=2 or a.shape!=b.shape or y.shape!=(len(a),) or pos.shape!=(len(a),) or np.any(pos<0) or np.any(pos>=len(a)) or not np.all(y==y[pos]) or not np.isfinite(a).all() or not np.isfinite(b).all() or temperature<=0:raise ValueError('invalid contrast inputs')
    use=np.ones(len(a),dtype=bool) if eligible is None else np.asarray(eligible,dtype=bool)
    if use.shape!=(len(a),) or not use.any():raise ValueError('no eligible anchors')
    na=np.sqrt((a*a).sum(1,keepdims=True)+1e-12);nb=np.sqrt((b*b).sum(1,keepdims=True)+1e-12)
    x=a/na;z=b/nb
    s=x@z.T/temperature;mask=y[:,None]!=y[None,:];mask[np.arange(len(a)),pos]=True
    if np.any(mask[use].sum(1)<2):raise ValueError('missing negatives')
    s=np.where(mask,s,-np.inf);m=s.max(1,keepdims=True);prob=np.exp(s-m);prob/=prob.sum(1,keepdims=True)
    loss=-np.log(np.maximum(prob[np.arange(len(a)),pos],1e-300))[use].mean()
    d=prob;d[np.arange(len(a)),pos]-=1;d[~use]=0;d/=use.sum()*temperature
    gx=d@z;gz=d.T@x
    return float(loss),(gx-x*(gx*x).sum(1,keepdims=True))/na,(gz-z*(gz*z).sum(1,keepdims=True))/nb

def cross_text_map(labels,text_ids):
    """Deterministic same-phone different-text control. Exclude absent alternatives."""
    y=np.asarray(labels);t=np.asarray(text_ids)
    if y.ndim!=1 or t.shape!=y.shape:raise ValueError('invalid labels')
    p=np.arange(len(y));ok=np.zeros(len(y),dtype=bool)
    for i in range(len(y)):
        z=np.flatnonzero((y==y[i])&(t!=t[i]))
        if len(z):p[i]=z[i%len(z)];ok[i]=True
    return p,ok

def paired_source_projection(differences,rank):
    """Train-only paired mean and residual-SVD nuisance projector.
    This is an output counterfactual, not proof hidden state lacks source info.
    Folding W @ P into a linear readout adds no inference parameters.
    """
    d=np.asarray(differences,dtype=np.float64)
    if d.ndim!=2 or not np.isfinite(d).all() or not isinstance(rank,int) or not 1<=rank<=min(d.shape):
        raise ValueError('invalid paired source differences')
    a=d.mean(0);n=np.linalg.norm(a)
    if n<=1e-12:raise ValueError('undefined mean source direction')
    a/=n
    z=d-(d@a)[:,None]*a
    _,values,v=np.linalg.svd(z,full_matrices=False)
    if rank>1 and values[rank-2]<=1e-12:raise ValueError('insufficient residual rank')
    q=np.linalg.qr(np.column_stack([a,v[:rank-1].T]))[0][:,:rank]
    return np.eye(d.shape[1])-q@q.T
