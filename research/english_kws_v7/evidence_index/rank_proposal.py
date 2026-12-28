"""Weak-boundary, same-budget proposal ranking; no label at inference."""
import numpy as np

def candidate_features(d,t,pcm,enroll_duration):
    d=np.asarray(d,float);tm=np.asarray(t);x=np.asarray(pcm)
    if d.ndim!=3 or d.shape[-1]!=2 or len(tm)!=len(d) or x.dtype!=np.int16 or x.ndim!=1 or len(enroll_duration)!=2 or min(enroll_duration)<=0:raise ValueError('invalid acoustic geometry')
    k,a,r=np.where(np.isfinite(d));st=tm[k-a]-880;end=tm[k]
    if len(k)==0:return np.empty((0,9)),np.empty((0,3),int)
    if np.any(a>k) or np.any(st<0) or np.any(end>len(x)):raise ValueError('unavailable geometry')
    cs=np.r_[0.,np.cumsum(x.astype(float)**2)]
    def logenergy(a,b):
        return np.log1p((cs[b]-cs[a])/np.maximum(1,b-a))
    before=logenergy(np.maximum(0,st-640),st);on=logenergy(st,np.minimum(end,st+640))
    tail=logenergy(np.maximum(st,end-640),end);prev=logenergy(np.maximum(st,end-1280),np.maximum(st,end-640))
    dur=np.log((end-st)/np.asarray(enroll_duration)[r]);whole=logenergy(st,end)
    # Negative distance, same-interval role margin and physically available duration/energy.
    features=np.stack([-d[k,a,r],d[k,a,1-r]-d[k,a,r],-np.abs(dur),dur,on-before,prev-tail,whole,on-whole,tail-whole],axis=1)
    if not np.isfinite(features).all():raise ValueError('bad feature')
    return features,np.stack([k,a,r],axis=1)

def group_loss(w,groups,l2=.02):
    w=np.asarray(w,float);loss=.5*l2*float(w@w);g=l2*w.copy()
    if not groups:raise ValueError('no bags')
    for X,pos in groups:
        if not pos.any() or pos.all():raise ValueError('invalid positive bag')
        v=X@w
        def soft(v):
            z=v-v.max();e=np.exp(z);return float(v.max()+np.log(e.sum())),e/e.sum()
        a,p=soft(v);b,q=soft(v[pos]);loss+=(a-b)/len(groups);g+=(p@X-q@X[pos])/len(groups)
    return loss,g

def fit_rank(groups,steps=200,lr=.1,l2=.02):
    w=np.zeros(groups[0][0].shape[1]);curve=[]
    for i in range(steps):
        l,g=group_loss(w,groups,l2);w-=lr*g
        if i in (0,steps-1):curve.append(float(l))
    return w,curve

def ranked_blocks(features,coords,weights,mean,sd,n_ticks,block=4):
    score=((features-mean)/sd)@weights;out=[]
    for a in range(0,n_ticks,block):
        e=min(n_ticks,a+block);I=np.flatnonzero((coords[:,0]>=a)&(coords[:,0]<e))
        if not len(I):continue
        i=I[int(np.argmax(score[I]))];k,age,r=coords[i]
        out.append((int(k-age),int(k),int(r),int(e-1),float(score[i])))
    return out
