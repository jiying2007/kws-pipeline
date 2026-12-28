"""Exact Viterbi occurrence alignment and confidence screening on declared paths."""
import numpy as np
def viterbi(logp,path):
    p=np.asarray(logp,float);y=np.asarray(path,int)
    if p.ndim!=2 or y.ndim!=1 or not len(y) or np.any(y<=0)or np.any(y>=p.shape[1])or not np.isfinite(p).all():raise ValueError('invalid path')
    if len(p)<len(y)+np.count_nonzero(y[1:]==y[:-1]):return None
    lab=np.zeros(2*len(y)+1,int);lab[1::2]=y;S=len(lab);a=np.full(S,-np.inf);a[:2]=p[0,lab[:2]];back=np.zeros((len(p),S),np.int16);skip=np.zeros(S,bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    for t in range(1,len(p)):
        v=np.stack([a,np.r_[-np.inf,a[:-1]],np.where(skip,np.r_[-np.inf,-np.inf,a[:-2]],-np.inf)])
        k=np.argmax(v,axis=0);back[t]=k;a=v[k,np.arange(S)]+p[t,lab]
    s=S-1 if a[-1]>=a[-2]else S-2
    if not np.isfinite(a[s]):return None
    state=np.empty(len(p),int);state[-1]=s
    for t in range(len(p)-1,0,-1):s-=int(back[t,s]);state[t-1]=s
    return [np.flatnonzero(state==2*i+1)for i in range(len(y))]
def peak(logp,frames,token,prob=.35,margin=.1):
    p=np.asarray(logp);frames=np.asarray(frames,int)
    if not len(frames):return None
    t=int(frames[np.argmax(p[frames,token])]);x=p[t];other=np.max(np.delete(x,token))
    if int(np.argmax(x))!=token or np.exp(x[token])<prob or x[token]-other<margin:return None
    return dict(tick=t,token=int(token),prob=float(np.exp(x[token])),margin=float(x[token]-other))
def check_peak(logp,record,prob=.30,margin=.0):
    p=np.asarray(logp);t=record['tick'];k=record['token']
    if not 0<=t<len(p)or not 0<=k<p.shape[1]:return False
    x=p[t];return bool(int(np.argmax(x))==k and np.exp(x[k])>=prob and x[k]-np.max(np.delete(x,k))>=margin)
def segment_tokens(path,choices):
    # Deterministic declared variant decomposition, never infer missing phones.
    memo={}
    def f(i,k):
        if i==len(choices):return []if k==len(path)else None
        if (i,k)in memo:return memo[i,k]
        for q in choices[i]:
            n=len(q)
            if tuple(path[k:k+n])==tuple(q):
                z=f(i+1,k+n)
                if z is not None:memo[i,k]=[list(range(k,k+n))]+z;return memo[i,k]
        memo[i,k]=None;return None
    return f(0,0)
