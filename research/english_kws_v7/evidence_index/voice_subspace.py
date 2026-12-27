"""Matched-identity nuisance directions estimated exclusively on development views."""
import numpy as np
def unit(x):
    x=np.asarray(x,float);return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def fit_subspace(x,identity,voice,remove=True,dim=32):
    x=np.asarray(x,float);identity=np.asarray(identity);voice=np.asarray(voice)
    if x.ndim!=2 or len(x)!=len(identity) or len(x)!=len(voice) or not np.isfinite(x).all():raise ValueError('invalid input')
    mu=x.mean(0);sd=np.maximum(x.std(0),.001);z=(x-mu)/sd
    groups=np.unique(identity);voices=np.unique(voice);proto=np.stack([z[identity==i].mean(0)for i in groups]);m={i:p for i,p in zip(groups,proto)}
    residual=np.stack([q-m[i]for q,i in zip(z,identity)]);offset=np.stack([residual[voice==v].mean(0)for v in voices]);offset-=offset.mean(0)
    _,sing,V=np.linalg.svd(offset,full_matrices=False);rank=min(len(voices)-1,int(np.sum(sing>1e-8)))if remove else 0;U=V[:rank]
    if rank:proto=proto-(proto@U.T)@U
    _,sv,A=np.linalg.svd(proto-proto.mean(0),full_matrices=False);n=min(dim,len(groups)-1,A.shape[0]);A=A[:n]
    return dict(mu=mu,sd=sd,nuisance=U,axes=A,voice_singular=sing,content_singular=sv[:n]),{i:unit(q@A.T)for i,q in zip(groups,proto)}
def transform(x,p,dim=32):
    z=(np.asarray(x,float)-p['mu'])/p['sd'];U=p['nuisance']
    if len(U):z=z-(z@U.T)@U
    z=z@p['axes'].T;out=np.zeros((*z.shape[:-1],dim));out[...,:z.shape[-1]]=z
    return unit(out)
def supervised_voice_loss(e,labels,temp=.2):
    e=np.asarray(e,float);labels=np.asarray(labels);n=len(e)
    if e.ndim!=2 or n<3 or len(labels)!=n or not np.isfinite(e).all()or temp<=0:raise ValueError('invalid voice loss')
    mask=~np.eye(n,dtype=bool);pos=(labels[:,None]==labels[None,:])&mask;nr=pos.sum(1);valid=nr>0
    if not valid.any():raise ValueError('no voice positives')
    logits=e@e.T/temp;logits=np.where(mask,logits,-np.inf);u=logits-np.max(logits,axis=1,keepdims=True);p=np.exp(u);p/=p.sum(1,keepdims=True)
    target=np.divide(pos,nr[:,None],out=np.zeros_like(p),where=nr[:,None]>0)
    loss=-np.sum(target[valid]*np.where(pos[valid],np.log(np.maximum(p[valid],1e-300)),0))/valid.sum()
    d=(p-target)*valid[:,None]/valid.sum()
    return float(loss),(d+d.T)@e/temp
def covariance_loss(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or not len(a):raise ValueError('invalid cov')
    A=a-a.mean(0);B=b-b.mean(0);C=A.T@B/len(a)
    return float(np.sum(C*C)),2*B@C.T/len(a),2*A@C/len(a)
