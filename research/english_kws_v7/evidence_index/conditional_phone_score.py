"""Binary local phone auxiliary for research-only conditional prefix evidence."""
import numpy as np
def score_loss(hidden,classes,roles,weights,bias,matched=False):
    H=np.asarray(hidden,float);p=np.asarray(classes,int);y=np.asarray(roles,float);W=np.asarray(weights,float);b=np.asarray(bias,float)
    n=len(H)
    if H.ndim!=2 or p.shape!=(n,)or y.shape!=(n,)or not n or W.ndim!=2 or W.shape[1]!=H.shape[1]or b.shape!=(len(W),)or np.any(p<0)or np.any(p>=len(W))or any(z not in (-1,1)for z in y)or not all(np.isfinite(t).all()for t in (H,W,b)):raise ValueError('bad local head inputs')
    s=(H*W[p]).sum(1)+b[p];loss=float(np.logaddexp(0,-y*s).mean())
    d=-y/(1+np.exp(np.clip(y*s,-700,700)))/n
    if matched:
        if n%4:raise ValueError('invalid matched shape')
        for i in range(0,n,4):
            if not np.all(p[i:i+4]==p[i])or not np.array_equal(y[i:i+4],[1,-1,1,-1]):raise ValueError('invalid matched roles')
            for k in (0,1):
                a=i+k;j=i+k+2;delta=s[a]-s[j];loss+=.1*delta**2/(n//2)
                d[a]+=.2*delta/(n//2);d[j]-=.2*delta/(n//2)
    dW=np.zeros_like(W);db=np.zeros_like(b);np.add.at(dW,p,d[:,None]*H);np.add.at(db,p,d)
    return loss,d[:,None]*W[p],dW,db,s
