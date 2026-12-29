"""Exact CTC posterior mass of at least one literal query completion in a frame zone.
Retain raw-label and KMP prefix state before zone. Earlier completions reset to
longest proper suffix-prefix, so repeated/overlapping completions are possible.
This is a score on fixed visible-window posteriors, not acoustic timestamp truth.
"""
import numpy as np

def recent_completion_batch(logps,query,last_frames):
    q=tuple(query)
    if not q or not isinstance(last_frames,int)or last_frames<1 or not logps:raise ValueError('invalid query or zone')
    tokens=sorted(set(q));mp={v:i+1 for i,v in enumerate(tokens)};q=tuple(mp[k]for k in query);C=len(tokens)+2;N=len(logps);lengths=np.array([len(a)for a in logps]);T=int(max(lengths));M=len(q)
    dest=np.zeros((M,C-1),int);hit=np.zeros_like(dest,bool)
    for s in range(M):
        for k in range(1,C):
            x=q[:s]+(k,)
            hit[s,k-1]=len(x)>=M and x[-M:]==q
            dest[s,k-1]=max(i for i in range(M)if i==0 or (len(x)>=i and x[-i:]==q[:i]))
    p=np.zeros((T,N,C));p[:,:,0]=1
    for i,x in enumerate(logps):
        a=np.asarray(x,float)
        if a.ndim!=2 or not len(a)or not np.isfinite(a).all()or min(tokens)<=0 or max(tokens)>=a.shape[1]:raise ValueError('invalid emissions')
        b=np.exp(a-a.max(1,keepdims=True));b/=b.sum(1,keepdims=True)
        p[:len(b),i,0]=b[:,0];p[:len(b),i,1:-1]=b[:,tokens]
        other=[k for k in range(1,b.shape[1])if k not in tokens];p[:len(b),i,-1]=b[:,other].sum(1)
    D=np.zeros((N,M,C));D[:,0,0]=1.;A=np.zeros(N)
    for t,r in enumerate(p):
        active=(t>=np.maximum(0,lengths-last_frames))&(t<lengths)
        total=D.sum(2);n=np.zeros_like(D);n[:,:,0]=total*r[:,0,None];n[:,:,1:]=D[:,:,1:]*r[:,None,1:]
        delta=np.maximum(total[:,:,None]-D[:,:,1:],0)*r[:,None,1:]
        for s in range(M):
            for k in range(C-1):
                v=delta[:,s,k]
                if hit[s,k]:
                    A+=np.where(active,v,0.);v=np.where(active,0.,v)
                n[:,dest[s,k],k+1]+=v
        D=n
    if np.max(np.abs(A+D.sum((1,2))-1))>1e-9:raise ValueError('mass conservation')
    return A
