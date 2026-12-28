"""Frozen acoustic query alignment and train-only phone prototype contrasts.
Viterbi alignment is a diagnostic hypothesis, never a ground-truth phone boundary.
"""
import numpy as np

def viterbi_batch(logps,query):
    q=tuple(query)
    if not q or not logps:raise ValueError('empty input')
    q=np.array(q,int);s=np.zeros(2*len(q)-1,int);s[::2]=q
    lengths=np.array([len(x)for x in logps]);N=len(logps);T=int(max(lengths));S=len(s)
    p=np.full((T,N,S),-np.inf);relative=[]
    for i,x in enumerate(logps):
        a=np.asarray(x,float)
        if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not np.all(q>0)or not np.all(q<a.shape[1]):raise ValueError("invalid emission or query")
        b=a-a.max(1,keepdims=True);relative.append(b);p[:len(b),i]=b[:,s]
    dp=np.full((N,S),-np.inf);pred=np.full((T,N,S),-1,np.int8);best=np.full(N,-np.inf);end=np.full(N,-1,int)
    skip=np.zeros(S,bool);skip[2:]=(s[2:]!=0)&(s[2:]!=s[:-2])
    for t in range(T):
        cand=np.full((3,N,S),-np.inf);cand[0]=dp;cand[1,:,1:]=dp[:,:-1];cand[2,:,2:]=np.where(skip[None,2:],dp[:,:-2],-np.inf)
        ix=np.argmax(cand,axis=0);v=np.max(cand,axis=0)
        start=v[:,0]<0;v[start,0]=0.;ix[start,0]=3
        dp=v+p[t];pred[t]=ix
        take=dp[:,-1]>best;best[take]=dp[take,-1];end[take]=t
    out=[]
    for i in range(N):
        if end[i]<0:out.append(None);continue
        t=int(end[i]);state=S-1;spans=[[]for _ in q]
        while t>=0:
            if state%2==0:spans[state//2].append(t)
            k=int(pred[t,i,state])
            if k==3:break
            state-=k;t-=1
        if not all(spans):out.append(None);continue
        spans=[np.array(a[::-1],int)for a in spans];out.append((float(best[i]),spans))
    return out

def proto_features(logps,acoustics,query,split,prototype,valid):
    q=np.array(query,int);N=len(logps)
    if not 0<split<len(q):raise ValueError('invalid split')
    A=viterbi_batch(logps,query);out=[]
    for x,h,a in zip(logps,acoustics,A):
        if a is None:out.append(np.r_[np.full(19,-20.),np.zeros(3)]);continue
        score,spans=a;t=np.array([s[np.argmax(x[s,k])] for s,k in zip(spans,q)])
        h=h[t,:prototype.shape[1]].astype(float);h/=np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-12)
        c=h@prototype.T;own=c[np.arange(len(q)),q];own=np.where(valid[q],own,0.)
        c[:,~valid]=-2.;c[np.arange(len(q)),q]=-2.
        margin=np.where(valid[q],own-c.max(1),0.)
        lp=x[t,q];rel=lp-x[t].max(1);gap=np.array([max(0,spans[j+1][0]-spans[j][-1]-1)for j in range(len(q)-1)])
        values=[score/len(q),rel.min(),rel.mean(),lp.min(),lp.mean(),gap.max()/10.,gap.mean()/10.,(spans[-1][-1]-spans[0][0]+1)/len(q)/10.,own.min(),own.mean(),margin.min(),margin.mean(),own[:split].min(),own[:split].mean(),own[split:].min(),own[split:].mean(),margin[:split].min(),margin[split:].min(),float(gap[split-1])/10.,valid[q].mean(),valid[q[:split]].mean(),valid[q[split:]].mean()]
        out.append(values)
    return np.asarray(out,float)
