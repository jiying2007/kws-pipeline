"""Separate presence log-odds and conditional identity in a segment lattice.

For two (or more) mutually exclusive roles, joint odds relative to blank
are exp(z_role+c). Presence odds sum these odds; conditional role is
softmax(z). This is an exact factorization, not independent sigmoid votes.
"""
import numpy as np

def factorize(z,correction):
    x=np.asarray(z,float);c=np.asarray(correction,float)
    if x.ndim!=3 or x.shape[:2]!=c.shape or np.isnan(x).any()or np.isposinf(x).any()or not np.isfinite(c).all():raise ValueError('lattice')
    valid=np.isfinite(x).any(2)
    u=np.logaddexp.reduce(x,axis=2);p=np.zeros_like(x)
    p[valid]=np.exp(x[valid]-u[valid,None])
    u=u+c
    return u,p,x+c[:,:,None]

def interval_mean(h,width):
    x=np.asarray(h,float)
    if x.ndim!=2 or not len(x)or not np.isfinite(x).all()or width<1:raise ValueError('hidden')
    T=len(x);W=min(T,width);out=np.zeros((T,W,x.shape[1]))
    pref=np.concatenate([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)])
    for a in range(W):out[a:,a]=(pref[a+1:]-pref[:T-a])/(a+1)
    return out

def mean_backward(g,T):
    grad=np.asarray(g,float)
    if grad.ndim!=3 or grad.shape[0]!=T or not np.isfinite(grad).all():raise ValueError('gradient')
    out=np.zeros((T+1,grad.shape[2]))
    for a in range(grad.shape[1]):
        q=grad[a:,a]/(a+1)
        out[:T-a]+=q;out[a+1:]-=q
    return np.cumsum(out[:-1],axis=0)

def pool_logmeanexp(x,mask):
    a=np.asarray(x,float);m=np.asarray(mask,bool)&np.isfinite(a)
    if not np.any(m):return None,np.zeros_like(a)
    v=a[m];mx=v.max();e=np.exp(v-mx);p=e/e.sum();g=np.zeros_like(a);g[m]=p
    return float(mx+np.log(np.mean(e))),g

def aux_loss(z,c,positive,negative,with_identity=True):
    u,p,_=factorize(z,c);gz=np.zeros_like(z);gc=np.zeros_like(c);S=dict(pos=0,neg=0,identity=0,missing_pos=0,missing_neg=0)
    pos=[];neg=[];identity=[]
    for role,m in positive:
        if not 0<=role<z.shape[2]:raise ValueError('role')
        q,g=pool_logmeanexp(u,m)
        if q is None:S['missing_pos']+=1;continue
        pos.append((np.logaddexp(0,-q),-np.exp(-np.logaddexp(0,q))*g))
        # Conditional identity pools role scores across exactly the same
        # fixed valid bags. No correction term in role identity.
        if with_identity:
            gmask=np.broadcast_to(np.asarray(m,bool)[:,:,None],z.shape)
            a,da=pool_logmeanexp(z,gmask)
            # both logmeans must share same denominator; use summed mass
            # for identity by adding back the exact valid path counts.
            b,db=pool_logmeanexp(z[:,:,role],m)
            if a is not None and b is not None:
                na=int(np.count_nonzero(gmask&np.isfinite(z)));nb=int(np.count_nonzero(np.asarray(m,bool)&np.isfinite(z[:,:,role])))
                gg=da.copy();gg[:,:,role]-=db
                identity.append((a+np.log(na)-b-np.log(nb),gg))
    for m in negative:
        q,g=pool_logmeanexp(u,m)
        if q is None:S['missing_neg']+=1;continue
        neg.append((np.logaddexp(0,q),np.exp(-np.logaddexp(0,-q))*g))
    loss=0.
    for items,w,name in [(pos,.5,'pos'),(neg,.2,'neg')]:
        S[name]=len(items)
        if items:
            loss+=w*float(np.mean([x[0]for x in items]))
            du=w*sum(x[1]for x in items)/len(items);gc+=du;gz+=du[:,:,None]*p
    S['identity']=len(identity)
    if identity:
        loss+=.2*float(np.mean([x[0]for x in identity]));gz+=.2*sum(x[1]for x in identity)/len(identity)
    return loss,gz,gc,S
